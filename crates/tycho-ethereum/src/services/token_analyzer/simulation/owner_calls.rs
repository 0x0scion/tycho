//! Owner calls that may lift a gate or change a fee, discovered from the bytecode.
//!
//! A candidate is a state-changing function taking no argument or one `bool`, `address` or
//! `uint`, that writes a storage field the transfer path reads. Each is called before the legs
//! run, by the caller `Callers` finds for it.

use std::collections::BTreeMap;

use alloy::primitives::{Address, B256, U256};
use futures::stream::{self, StreamExt};
use tracing::warn;

use super::{
    callers::{Callers, PrivilegedCall, MAX_PRIVILEGED_CALLS, PRIVILEGED_CALL_CONCURRENCY},
    code::CodeSummary,
    error::AnalysisError,
    market::Market,
    scenario::{Outcome, Scenario},
    simulator::Simulator,
    trace::TracedLegs,
};

/// Smallest `uintN` that holds `large_number()`.
const LARGE_NUMBER_MIN_BITS: usize = 104;

/// The argument an owner call passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Argument {
    None,
    Bool(bool),
    Uint(U256),
    Address(Address),
}

impl Argument {
    /// Values tried for a function taking one argument of `abi_type`, most useful first.
    /// `None` when the type is not one a switch or setter takes.
    fn candidates(abi_type: &str, pool: Address) -> Option<Vec<Argument>> {
        match abi_type {
            "" => Some(vec![Argument::None]),
            "bool" => Some(vec![Argument::Bool(true), Argument::Bool(false)]),
            "address" => Some(vec![Argument::Address(pool)]),
            _ => {
                let bits: usize = abi_type
                    .strip_prefix("uint")?
                    .parse()
                    .ok()?;
                // 0 turns a fee off, for `fee_probes`; the large value lifts absolute limits
                // above any supply.
                let mut values = vec![Argument::Uint(U256::ZERO)];
                if bits >= LARGE_NUMBER_MIN_BITS {
                    values.push(Argument::Uint(large_number()));
                }
                Some(values)
            }
        }
    }

    /// Ordering for `MAX_PRIVILEGED_CALLS`: switches before setters.
    fn priority(self) -> u8 {
        match self {
            Argument::None | Argument::Bool(_) => 0,
            Argument::Address(_) => 1,
            Argument::Uint(_) => 2,
        }
    }

    fn label(self) -> String {
        match self {
            Argument::None => "()".to_string(),
            Argument::Bool(v) => format!("({v})"),
            Argument::Uint(v) if v == large_number() => "(1e30)".to_string(),
            Argument::Uint(v) => format!("({v})"),
            Argument::Address(_) => "(pool)".to_string(),
        }
    }

    fn encode(self) -> Option<[u8; 32]> {
        match self {
            Argument::None => None,
            Argument::Bool(v) => Some(U256::from(u8::from(v)).to_be_bytes()),
            Argument::Uint(v) => Some(v.to_be_bytes()),
            Argument::Address(a) => Some(a.into_word().0),
        }
    }
}

/// 10^30: above the raw supply of any token in practice, small enough that limit arithmetic
/// on it does not overflow.
pub fn large_number() -> U256 {
    U256::from(10u64).pow(U256::from(30))
}

/// One owner call to try.
pub type Unlock = PrivilegedCall<Argument>;

impl Unlock {
    pub fn name(&self) -> String {
        format!("{}{}", self.selector, self.argument.label())
    }
}

/// A scenario and the owner call it tries.
pub struct Probe {
    pub scenario: Scenario,
    pub unlock: Unlock,
}

/// Scenarios that may lift a gate: each candidate call alone. Number setters called with 0 are
/// left out: they only turn fees off.
fn unlock_probes(unlocks: &[Unlock]) -> Vec<Probe> {
    let mut probes = Vec::new();
    for unlock in unlocks {
        if unlock.argument == Argument::Uint(U256::ZERO) {
            continue;
        }
        let name = format!("unlock:{}", unlock.name());
        let scenario = Scenario::new(&name, vec![unlock.tx.clone()]);
        probes.push(Probe { scenario, unlock: unlock.clone() });
    }
    probes
}

/// Scenarios that may change the fee: each number setter called with zero.
fn fee_probes(unlocks: &[Unlock]) -> Vec<Probe> {
    let mut probes = Vec::new();
    for unlock in unlocks {
        if unlock.argument != Argument::Uint(U256::ZERO) {
            continue;
        }
        let name = format!("fee:{}", unlock.name());
        let scenario = Scenario::new(&name, vec![unlock.tx.clone()]);
        probes.push(Probe { scenario, unlock: unlock.clone() });
    }
    probes
}

/// Calls to every state-changing function that takes at most one `bool`, `address` or
/// `uint` argument and writes a field the transfer path reads. Each is tried with every value
/// from `Argument::candidates`; switches come first when the list is cut to
/// `MAX_PRIVILEGED_CALLS`.
///
/// Functions writing the owner field are left out: making the pool the owner exempts it from
/// the token's checks, which unlocks nothing an owner would do.
fn candidate_unlocks(
    code: &CodeSummary,
    token: Address,
    pool: Address,
    callers: &Callers,
    traced_reads: &BTreeMap<B256, B256>,
) -> Vec<Unlock> {
    let transfer_path = code.transfer_path_slots(traced_reads);
    let owner_fields = code.owner_fields();
    let mut unlocks = callers.calls_to_each_function(code, token, |function| {
        let Some(values) = function
            .arguments
            .as_deref()
            .and_then(|args| Argument::candidates(args, pool))
        else {
            return Vec::new();
        };
        if !code.writes_slot(&function.selector, &transfer_path) ||
            code.writes_field(&function.selector, &owner_fields)
        {
            return Vec::new();
        }
        values
            .into_iter()
            .map(|argument| (argument, argument.encode().into_iter().collect()))
            .collect()
    });
    unlocks.sort_by_key(|u| u.argument.priority());
    unlocks.truncate(MAX_PRIVILEGED_CALLS);
    unlocks
}

/// Runs the owner calls worth trying, each followed by the legs, and returns the outcome of each.
/// A call that could not be simulated is left out.
pub async fn outcomes_of_owner_calls(
    simulator: &Simulator,
    code: &CodeSummary,
    callers: &Callers,
    traces: &TracedLegs,
    base: &Outcome,
) -> Vec<(Probe, Outcome)> {
    let probes = select_owner_call_probes(simulator.market(), code, callers, traces, base);
    let runs: Vec<_> = probes
        .iter()
        .map(|probe| simulator.outcome_of(&probe.scenario))
        .collect();
    let outcomes: Vec<Result<Outcome, AnalysisError>> = stream::iter(runs)
        .buffered(PRIVILEGED_CALL_CONCURRENCY)
        .collect()
        .await;
    let mut completed = Vec::with_capacity(probes.len());
    for (probe, outcome) in probes.into_iter().zip(outcomes) {
        match outcome {
            Ok(outcome) => completed.push((probe, outcome)),
            Err(error) => {
                let token = simulator.market().token;
                warn!(?token, scenario = probe.scenario.name, %error, "Probe failed")
            }
        }
    }
    completed
}

/// Owner-call scenarios worth running: unlocks when the legs fail for a reason other than the
/// sell alone, fee changes when the token charges a fee. Only functions with a caller run.
fn select_owner_call_probes(
    market: &Market,
    code: &CodeSummary,
    callers: &Callers,
    traces: &TracedLegs,
    outcome: &Outcome,
) -> Vec<Probe> {
    let unlocks =
        candidate_unlocks(code, market.token, market.pool, callers, &traces.read_only_slots);
    if outcome.all_legs_ok() {
        if outcome.fees().max_tax() > 0 {
            return fee_probes(&unlocks);
        }
        return Vec::new();
    }
    if outcome.only_sell_failed() {
        return Vec::new();
    }
    unlock_probes(&unlocks)
}
