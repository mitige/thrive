//! Continuous-time event taxonomy and zero-allocation per-arena priority queue (`Spec 01 §4`).

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

pub const ACTOR_BALL: u8 = 254;
pub const ACTOR_WORLD: u8 = 255;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EventKind {
    // 1. Physics CCD / Swept TOI Events
    BallArenaToi = 0,
    CarBallToi = 1,
    CarArenaToi = 2,
    CarCarToi = 3,
    GoalPlaneCross = 4,
    BoostPadEnter = 5,

    // 2. Exact Scheduled Mechanics & World Timers (f64 timestamps)
    JumpMinEnd = 10,
    JumpHoldEnd = 11,
    FlipWindowExpire = 12,
    DodgeZDampStart = 13,
    DodgeZDampEnd = 14,
    DodgeTorqueEnd = 15,
    FlipPitchlockEnd = 16,
    BoostMinEnd = 17,
    BoostEmpty = 18,
    SupersonicGraceEnd = 19,
    ExtraForceReady = 20,
    AutoFlipEnd = 21,
    PadRespawn = 22,
    DemoRespawn = 23,
    MatchPhaseBoundary = 24,

    // 3. Adaptive Contact-Island & Cognitive/Motor Wakeup Events
    ContactIslandStep = 30,
    MotorSplineKnot = 31,
    CognitiveWakeup = 32,
    ExternalParitySync = 33,
}

impl EventKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::BallArenaToi,
            1 => Self::CarBallToi,
            2 => Self::CarArenaToi,
            3 => Self::CarCarToi,
            4 => Self::GoalPlaneCross,
            5 => Self::BoostPadEnter,
            10 => Self::JumpMinEnd,
            11 => Self::JumpHoldEnd,
            12 => Self::FlipWindowExpire,
            13 => Self::DodgeZDampStart,
            14 => Self::DodgeZDampEnd,
            15 => Self::DodgeTorqueEnd,
            16 => Self::FlipPitchlockEnd,
            17 => Self::BoostMinEnd,
            18 => Self::BoostEmpty,
            19 => Self::SupersonicGraceEnd,
            20 => Self::ExtraForceReady,
            21 => Self::AutoFlipEnd,
            22 => Self::PadRespawn,
            23 => Self::DemoRespawn,
            24 => Self::MatchPhaseBoundary,
            30 => Self::ContactIslandStep,
            31 => Self::MotorSplineKnot,
            32 => Self::CognitiveWakeup,
            33 => Self::ExternalParitySync,
            _ => return None,
        })
    }
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct SimEvent {
    pub time: f64,
    pub generation: u32,
    pub kind: u8,
    pub actor_a: u8,
    pub actor_b: u8,
    pub flags: u8,
}

impl SimEvent {
    #[inline]
    pub const fn new(
        time: f64,
        generation: u32,
        kind: EventKind,
        actor_a: u8,
        actor_b: u8,
    ) -> Self {
        Self {
            time,
            generation,
            kind: kind as u8,
            actor_a,
            actor_b,
            flags: 0,
        }
    }

    #[inline]
    pub fn event_kind(&self) -> Option<EventKind> {
        EventKind::from_u8(self.kind)
    }
}

/// Fixed-capacity GPU-layout-identical min-time event queue (`CAP = 64` per arena, zero heap alloc).
#[derive(Clone, Debug)]
pub struct EventQueue<const CAP: usize = 64> {
    slots: [SimEvent; CAP],
    len: usize,
}

impl<const CAP: usize> Default for EventQueue<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> EventQueue<CAP> {
    pub const fn new() -> Self {
        Self {
            slots: [SimEvent {
                time: f64::INFINITY,
                generation: 0,
                kind: 0,
                actor_a: 0,
                actor_b: 0,
                flags: 0,
            }; CAP],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Push event; if full, evicts the latest-timestamp entry when the new event is earlier.
    pub fn push(&mut self, ev: SimEvent) {
        if !ev.time.is_finite() {
            return;
        }
        if self.len < CAP {
            self.slots[self.len] = ev;
            self.len += 1;
            return;
        }
        // Evict furthest-future slot if ev is earlier
        let mut worst_i = 0usize;
        let mut worst_t = self.slots[0].time;
        for i in 1..CAP {
            if self.slots[i].time > worst_t {
                worst_t = self.slots[i].time;
                worst_i = i;
            }
        }
        if ev.time < worst_t {
            self.slots[worst_i] = ev;
        }
    }

    /// Peek minimum timestamp without removing.
    pub fn peek_min_time(&self) -> Option<f64> {
        if self.len == 0 {
            return None;
        }
        let mut best = self.slots[0].time;
        for i in 1..self.len {
            if self.slots[i].time < best {
                best = self.slots[i].time;
            }
        }
        Some(best)
    }

    /// Pop earliest event whose `time <= max_time`, skipping stale generations in O(1) per entry.
    pub fn pop_valid(&mut self, max_time: f64, mut is_valid: impl FnMut(&SimEvent) -> bool) -> Option<SimEvent> {
        loop {
            if self.len == 0 {
                return None;
            }
            let mut best_i = 0usize;
            let mut best_t = self.slots[0].time;
            for i in 1..self.len {
                let t = self.slots[i].time;
                if t < best_t
                    || (t == best_t && self.slots[i].kind < self.slots[best_i].kind)
                {
                    best_t = t;
                    best_i = i;
                }
            }
            if best_t > max_time {
                return None;
            }
            let ev = self.slots[best_i];
            self.len -= 1;
            self.slots[best_i] = self.slots[self.len];
            if is_valid(&ev) {
                return Some(ev);
            }
        }
    }
}
