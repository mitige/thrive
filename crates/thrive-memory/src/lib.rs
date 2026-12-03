//! `thrive-memory`: Three-tier bitemporal memory system (`Spec 02 §4.1`):
//! 1. [`working_memory`]: 16-slot latent working memory (`d = 256`, CPU reference + GPU-resident
//!    BF16 [`GpuWorkingMemory`] supporting up to `16,384` cars in `128 MiB` BF16), Schlag et al.
//!    (2021) gated fast-weight writes, object permanence staleness (`obs_age_secs`), and top-7
//!    retrieval (`5` working slots + `2` Gollwitzer intention cue slots).
//! 2. [`episodic`]: Bitemporal append-only JSONL episodic store (`valid_from`, `valid_until`,
//!    `tx_ingested`, `tx_superseded`, supersede-never-delete), `ARC` synaptic tag priority,
//!    anti-competition MMR deduplication (`"absent channel != hidden prior"`), and `16 MiB` rotation.
//! 3. [`organs`]: Semantic [`PlayOrgan`] store (`Believed -> Applicable -> Consolidated -> Invalidated`,
//!    CPU + GPU K-Means++ clustering & `NTRK2/BDNF` splits) and Gollwitzer [`ImplementationIntention`]
//!    cue-action store (`cos >= 0.78`).

pub mod episodic;
pub mod organs;
pub mod working_memory;

pub use episodic::{
    ArcTagWeights, ChannelBreakdown, DEFAULT_LOG_ROTATION_BYTES, EpisodeRecord, EpisodeTag,
    EpisodicHit, EpisodicJournalEntry, EpisodicQuery, EpisodicStore, NewEpisode, RetrievalWeights,
    normalize_simplex,
};
pub use organs::{
    ActionMode, CREB1_CONSOLIDATION_PASS_RATE, CalibrationState, DEFAULT_BDNF_SPLIT_THRESHOLD,
    INTENTION_COSINE_THRESHOLD, ImplementationIntention, IntentionStore, NTRK2_BDNF_EXP_COUPLING,
    PlayOrgan, PlayOrganStore, ProxyChannelId, cosine_similarity, l2_norm, normalize_256,
};
pub use working_memory::{
    EntityMemoryKind, GpuTop5Batch, GpuWorkingMemory, MAX_GPU_CARS, MAX_GPU_SLOTS_BF16_BYTES,
    TOP_ENTITY_WORKING_SLOTS, TOP_INTENTION_CUE_SLOTS, TOP_RETRIEVED_SLOTS, Top7WorkingSlots,
    WORKING_MEMORY_SLOTS, WORKING_SLOT_DIM, WorkingMemory, WorkingSlot,
};
