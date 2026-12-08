//! Composable model architectures, hybrid KV+GDN cache arena, chat templates,
//! and single-command-buffer Metal execution runtime for Qwen3.5 and Inkling-2-Mini.

pub mod chat;
pub mod cpu;
pub mod dispatch;
pub mod inkling2_cpu;
pub mod inkling2_metal;
pub mod metal_engine;

pub use chat::{
    ChatMessage, MerlinTokenizer, Role, TokenizerError, format_inkling2_chat, format_qwen35_chat,
};
pub use cpu::{CpuLinearWeight, ForwardTrace, ModelError, Qwen35CpuModel};
pub use dispatch::{MerlinMetalModel, MerlinMetalSession};
pub use inkling2_cpu::{Inkling2CpuModel, Inkling2ForwardTrace, RoutedMoeBlock};
pub use inkling2_metal::{Inkling2MetalModel, Inkling2MetalSession};
pub use metal_engine::{
    GdnPrecision, KvPrecision, Qwen35MetalModel, Qwen35MetalSession, WeightPrecision,
    WeightStorageMode,
};
