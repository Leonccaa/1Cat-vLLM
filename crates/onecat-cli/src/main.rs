// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Single-binary Rust CLI (`onecat doctor | plan | pack | engram | rebalance-pp | audit-ptx | verify | cache | bench | serve | router`).

mod audit_ptx;
mod backend_card;
mod bench;
mod bench_report;
mod cache_cmd;
mod cli_args;
mod doctor;
mod engram_cmd;
mod image;
mod mixed_load_args;
mod preflight;
mod stage_args;
mod verify_ci;
mod verify_prefix;
mod verify_prefix_fixture;
mod video;

use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use onecat_engine::OnecatEngine;
use onecat_ops::query_backend_info;
use onecat_plan::{DEFAULT_TP_WIDTH, EngineConfig, KvCodecKind, SM70ExecutionPlan};
use onecat_weights::RebalanceStageRequest;
use tracing_subscriber::EnvFilter;

use crate::audit_ptx::{AuditPtxArgs, run_audit_ptx};
use crate::bench::{BenchOptions, run_bench};
use crate::cache_cmd::{
    PackCliArgs, PackOverlayArgs, resolve_auto_tp, resolve_model_and_pack, resolve_mtp_steps,
    run_cache_clear, run_cache_ls, run_pack, run_rebalance_pp,
};
use crate::cli_args::{
    CacheAction, Cli, Commands, parse_lora_spec, resolve_bench_max_concurrency,
    resolve_bench_max_context, resolve_explicit_or_auto_concurrency,
};
use crate::doctor::run_doctor;
use crate::engram_cmd::run_engram;
use crate::preflight::{
    PreflightInput, preflight_model_and_overlays, resolve_preflight_plan_with_scheduler,
};
use crate::verify_ci::{VerifyArgs, run_verify};

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    if matches!(
        &cli.command,
        Commands::Serve { stage, .. } | Commands::Bench { stage, .. } if stage.is_single_stage()
    ) {
        onecat_ops::ensure_eager_cuda_module_loading();
    }
    // Before the first backend call: the first card of this process's pipeline stage selects the
    // backend library that the ABI check loads.
    if let Some(card) = cli.command.backend_card()? {
        onecat_ops::select_backend_card(card)?;
    }
    onecat_ops::verify_abi_version()?;
    match cli.command {
        Commands::Image(args) => image::run(args),
        Commands::Video(args) => video::run(args),
        Commands::Doctor { min_sm_clock, json } => run_doctor(min_sm_clock, json),
        Commands::Engram {
            model,
            out,
            layers,
            no_verify,
        } => run_engram(&model, &out, &layers, no_verify),
        Commands::Pack {
            model,
            out,
            stage,
            pp_stage,
            layer_split,
            dflash2_dir,
            dspark_dir,
            embed_from,
            mmproj,
            qpn2,
            no_dedup_replicated,
            shard_embed,
            refresh_tokenizer,
        } => run_pack(PackCliArgs {
            model,
            out,
            layout: stage
                .layout_with_tp(|tp| tp.unwrap_or(DEFAULT_TP_WIDTH))?
                .at_stage(pp_stage)?,
            layer_split,
            dflash2_dir,
            dspark_dir,
            embed_from,
            mmproj,
            qpn2,
            dedup_replicated: !no_dedup_replicated,
            shard_embed,
            refresh_tokenizer,
        }),
        Commands::RebalancePp {
            sources,
            out,
            pp_stage,
            start_layer,
            end_layer,
            tp,
            keep_non_layer_from,
            shard_embed_tokens,
            shard_dflash2_fc,
            shard_dflash2_conv,
        } => {
            let resolved_keep = onecat_weights::resolve_rebalance_keep_non_layer_from(
                &sources,
                pp_stage,
                keep_non_layer_from,
            )?;
            run_rebalance_pp(RebalanceStageRequest {
                sources,
                out_dir: out,
                pp_stage,
                start_layer,
                end_layer,
                tp_size: tp,
                keep_non_layer_from: resolved_keep,
                shard_embed_tokens,
                shard_dflash2_fc,
                shard_dflash2_conv,
            })
        }
        Commands::AuditPtx {
            artifact,
            strict,
            arch,
            max_regs,
            max_lmem,
            json_out,
        } => run_audit_ptx(AuditPtxArgs {
            artifact,
            strict,
            arch,
            max_regs,
            max_lmem,
            json_out,
        }),
        Commands::Verify {
            binary,
            models_root,
            packs_root,
            base_url,
            cold_base_url,
            model,
            baseline_json,
            max_regression_pct,
            max_ready_s,
            min_sm_mhz,
            tp,
            skip_hw_check,
            no_spec_dynamic,
            prefix_contract,
            max_prefix_logprob_delta,
            json_out,
        } => {
            run_verify(VerifyArgs {
                binary,
                models_root,
                packs_root,
                base_url,
                cold_base_url,
                model,
                baseline_json,
                max_regression_pct,
                max_ready_s,
                min_sm_mhz,
                tp,
                skip_hw_check,
                no_spec_dynamic,
                prefix_contract,
                max_prefix_logprob_delta,
                json_out,
            })
            .await
        }
        Commands::Cache { action } => match action {
            CacheAction::Ls { cache_dir } => run_cache_ls(cache_dir.as_deref()),
            CacheAction::Clear { cache_dir } => run_cache_clear(cache_dir.as_deref()),
        },
        Commands::Plan {
            model,
            pack_dir,
            cache_dir: _,
            dflash2_dir,
            dspark_dir,
            embed_from,
            mmproj,
            shard_embed,
            stage,
            pp_stage,
            devices,
            max_context,
            max_concurrency,
            prefill_chunk,
            kv_codec,
            gpu_memory_util,
            min_sm_clock,
            mtp_steps,
            hicache_gb,
            no_spec_dynamic,
            no_prefix_cache,
            no_strict,
            json,
            scheduler,
        } => {
            let sched_policy = scheduler.into_policy_config_with_hicache(hicache_gb)?;
            let hicache_gb = hicache_gb.unwrap_or(0.0);
            let layout = stage
                .layout_with_tp(|tp| resolve_auto_tp(tp, &devices, &model, pack_dir.as_deref()))?
                .at_stage(pp_stage.unwrap_or(0))?;
            let overlays = PackOverlayArgs {
                dflash2_dir,
                dspark_dir,
                embed_from,
                mmproj,
                prepack_qpn2: true,
                shard_embed,
            };
            let pre = preflight_model_and_overlays(&PreflightInput {
                model: &model,
                pack_dir: pack_dir.as_deref(),
                layout: &layout,
                strict_stage: pp_stage.is_some(),
                overlays: &overlays,
            })?;
            let defaults = EngineConfig::default();
            let cfg = EngineConfig {
                stage_layout: layout,
                devices,
                max_context: max_context.unwrap_or(0),
                max_concurrency: resolve_explicit_or_auto_concurrency(max_concurrency)?,
                prefill_chunk,
                kv_codec: KvCodecKind::parse_str(&kv_codec)?,
                gpu_memory_util,
                strict_plan: !no_strict,
                min_sm_clock_mhz: min_sm_clock.unwrap_or(0),
                hicache_cpu_gb: hicache_gb,
                spec_dynamic: !no_spec_dynamic,
                enable_prefix_cache: !no_prefix_cache,
                ..defaults
            };
            let hw = SM70ExecutionPlan::probe_devices(&cfg)?;
            let plan = resolve_preflight_plan_with_scheduler(
                &pre,
                cfg,
                mtp_steps,
                &hw,
                sched_policy,
                &query_backend_info()?,
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                plan.print_manifest();
            }
            Ok(())
        }
        Commands::Bench {
            pack_dir,
            cache_dir,
            dflash2_dir,
            dspark_dir,
            embed_from,
            mmproj,
            shard_embed,
            model,
            stage,
            pp_stage,
            pp_master,
            devices,
            prefill_lens,
            decode_steps,
            concurrency,
            max_concurrency,
            max_context,
            prefill_chunk,
            kv_codec,
            gpu_memory_util,
            prompt,
            mtp_steps,
            hicache_gb,
            no_spec_dynamic,
            no_prefix_cache,
            no_cudagraph,
            no_repack_qpn2,
            no_strict,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            seed,
            prefix_mode,
            spec_gpu_timing,
            scheduler,
        } => {
            let sched_policy = scheduler.into_policy_config_with_hicache(hicache_gb)?;
            let hicache_gb = hicache_gb.unwrap_or(0.0);
            let resolved_max_concurrency =
                resolve_bench_max_concurrency(concurrency, max_concurrency)?;
            let resolved_max_context =
                resolve_bench_max_context(max_context, &prefill_lens, decode_steps)?;
            let parsed_kv_codec = KvCodecKind::parse_str(&kv_codec)?;
            let layout = stage
                .layout_with_tp(|tp| resolve_auto_tp(tp, &devices, &model, pack_dir.as_deref()))?
                .at_stage(pp_stage)?;
            let overlays = PackOverlayArgs {
                dflash2_dir,
                dspark_dir,
                embed_from,
                mmproj,
                prepack_qpn2: !no_repack_qpn2,
                shard_embed,
            };
            let pre = preflight_model_and_overlays(&PreflightInput {
                model: &model,
                pack_dir: pack_dir.as_deref(),
                layout: &layout,
                strict_stage: true,
                overlays: &overlays,
            })?;
            let defaults = EngineConfig::default();
            if pre.existing_pack_dir.as_os_str().is_empty() && layout.own_stage() == 0 {
                let pre_cfg = EngineConfig {
                    stage_layout: layout.clone(),
                    devices: devices.clone(),
                    max_context: resolved_max_context,
                    max_concurrency: resolved_max_concurrency,
                    prefill_chunk,
                    kv_codec: parsed_kv_codec,
                    gpu_memory_util,
                    strict_plan: !no_strict,
                    enable_cudagraph: !no_cudagraph,
                    repack_qpn2_on_load: !no_repack_qpn2,
                    hicache_cpu_gb: hicache_gb,
                    spec_dynamic: !no_spec_dynamic,
                    enable_prefix_cache: !no_prefix_cache,
                    ..defaults.clone()
                };
                let hw = SM70ExecutionPlan::probe_devices(&pre_cfg)?;
                resolve_preflight_plan_with_scheduler(
                    &pre,
                    pre_cfg,
                    mtp_steps,
                    &hw,
                    sched_policy,
                    &query_backend_info()?,
                )?;
            }
            let (effective_model_dir, resolved_pack, effective_served_name) =
                resolve_model_and_pack(
                    &model,
                    pack_dir.as_deref(),
                    cache_dir.as_deref(),
                    None,
                    &layout,
                    overlays,
                )?;
            let cfg = EngineConfig {
                mtp_steps: resolve_mtp_steps(mtp_steps, &resolved_pack, defaults.mtp_steps)?,
                model_path: effective_model_dir,
                pack_dir: resolved_pack,
                served_name: effective_served_name,
                stage_layout: layout,
                pp_master,
                devices,
                max_context: resolved_max_context,
                max_concurrency: resolved_max_concurrency,
                prefill_chunk,
                kv_codec: parsed_kv_codec,
                gpu_memory_util,
                strict_plan: !no_strict,
                enable_cudagraph: !no_cudagraph,
                repack_qpn2_on_load: !no_repack_qpn2,
                hicache_cpu_gb: hicache_gb,
                spec_dynamic: !no_spec_dynamic,
                enable_prefix_cache: !no_prefix_cache,
                ..defaults
            };
            if cfg.pp_stage() > 0 {
                return onecat_engine::pp_worker::run_pp_worker_with_scheduler_config(
                    cfg,
                    sched_policy,
                );
            }
            let bench_sampling = onecat_engine::SamplingParams {
                temperature,
                top_p,
                top_k,
                min_p,
                repetition_penalty,
                max_tokens: decode_steps,
                seed,
                ..onecat_engine::SamplingParams::default()
            };
            run_bench(
                cfg,
                BenchOptions {
                    prefill_lens: &prefill_lens,
                    decode_steps,
                    concurrency,
                    max_concurrency_explicit: max_concurrency.is_some(),
                    prompt: &prompt,
                    bench_sampling,
                    prefix_mode,
                    spec_gpu_timing,
                    scheduler_policy: sched_policy,
                },
            )
            .await
        }
        Commands::Serve {
            force_include_usage,
            pack_dir,
            cache_dir,
            dflash2_dir,
            dspark_dir,
            embed_from,
            mmproj,
            shard_embed,
            model,
            served_name,
            stage,
            pp_stage,
            pp_master,
            devices,
            host,
            port,
            max_context,
            max_concurrency,
            prefill_chunk,
            kv_codec,
            gpu_memory_util,
            min_sm_clock,
            default_greedy,
            default_chat_template_kwargs,
            mtp_steps,
            hicache_gb,
            no_spec_dynamic,
            no_prefix_cache,
            no_cudagraph,
            no_repack_qpn2,
            no_strict,
            api_key,
            otel_endpoint,
            default_max_tokens,
            allowed_local_media_path,
            allow_private_media_urls,
            cors_allow_origin,
            audio,
            max_body_mb,
            max_queue_depth,
            request_timeout_s,
            lora,
            pd_prefill,
            pd_min_prompt,
            scheduler,
        } => {
            // Stage 0 serves HTTP. It takes the port before any weight is read, so that a port
            // in use ends the start at once and not after the load.
            let reserved_port = (pp_stage == 0)
                .then(|| onecat_serve::ReservedPort::bind(&host, port))
                .transpose()?;
            let sched_policy = scheduler.into_policy_config_with_hicache(hicache_gb)?;
            let hicache_gb = hicache_gb.unwrap_or(0.0);
            let default_chat_template_kwargs = default_chat_template_kwargs
                .as_deref()
                .map(cli_args::parse_default_chat_template_kwargs)
                .transpose()?;
            let startup_loras: Vec<(String, std::path::PathBuf)> = lora
                .iter()
                .map(|spec| parse_lora_spec(spec))
                .collect::<Result<Vec<_>>>()?;
            let parsed_kv_codec = KvCodecKind::parse_str(&kv_codec)?;
            let layout = stage
                .layout_with_tp(|tp| resolve_auto_tp(tp, &devices, &model, pack_dir.as_deref()))?
                .at_stage(pp_stage)?;
            let overlays = PackOverlayArgs {
                dflash2_dir,
                dspark_dir,
                embed_from,
                mmproj,
                prepack_qpn2: !no_repack_qpn2,
                shard_embed,
            };
            let pre = preflight_model_and_overlays(&PreflightInput {
                model: &model,
                pack_dir: pack_dir.as_deref(),
                layout: &layout,
                strict_stage: true,
                overlays: &overlays,
            })?;
            let resolved_max_concurrency = resolve_explicit_or_auto_concurrency(max_concurrency)?;
            let defaults = EngineConfig::default();
            if pre.existing_pack_dir.as_os_str().is_empty() && layout.own_stage() == 0 {
                let pre_cfg = EngineConfig {
                    stage_layout: layout.clone(),
                    devices: devices.clone(),
                    max_context: max_context.unwrap_or(0),
                    max_concurrency: resolved_max_concurrency,
                    prefill_chunk,
                    kv_codec: parsed_kv_codec,
                    gpu_memory_util,
                    strict_plan: !no_strict,
                    enable_cudagraph: !no_cudagraph,
                    min_sm_clock_mhz: min_sm_clock.unwrap_or(0),
                    repack_qpn2_on_load: !no_repack_qpn2,
                    hicache_cpu_gb: hicache_gb,
                    spec_dynamic: !no_spec_dynamic,
                    enable_prefix_cache: !no_prefix_cache,
                    ..defaults.clone()
                };
                let hw = SM70ExecutionPlan::probe_devices(&pre_cfg)?;
                resolve_preflight_plan_with_scheduler(
                    &pre,
                    pre_cfg,
                    mtp_steps,
                    &hw,
                    sched_policy,
                    &query_backend_info()?,
                )?;
            }
            let (effective_model_dir, resolved_pack, effective_served_name) =
                resolve_model_and_pack(
                    &model,
                    pack_dir.as_deref(),
                    cache_dir.as_deref(),
                    served_name,
                    &layout,
                    overlays,
                )?;
            let cfg = EngineConfig {
                mtp_steps: resolve_mtp_steps(mtp_steps, &resolved_pack, defaults.mtp_steps)?,
                model_path: effective_model_dir,
                pack_dir: resolved_pack,
                served_name: effective_served_name,
                stage_layout: layout,
                pp_master,
                devices,
                max_context: max_context.unwrap_or(0),
                max_concurrency: resolved_max_concurrency,
                prefill_chunk,
                kv_codec: parsed_kv_codec,
                gpu_memory_util,
                strict_plan: !no_strict,
                enable_cudagraph: !no_cudagraph,
                // Idle V100 GPUs sit at 135 MHz (P8); only hard-enforce min_sm_clock when explicitly requested.
                min_sm_clock_mhz: min_sm_clock.unwrap_or(0),
                host: host.clone(),
                port,
                repack_qpn2_on_load: !no_repack_qpn2,
                hicache_cpu_gb: hicache_gb,
                spec_dynamic: !no_spec_dynamic,
                enable_prefix_cache: !no_prefix_cache,
                ..defaults
            };
            if cfg.pp_stage() > 0 {
                return onecat_engine::pp_worker::run_pp_worker_with_scheduler_config(
                    cfg,
                    sched_policy,
                );
            }
            let resolved_otel_endpoint =
                otel_endpoint.filter(|s| !s.trim().is_empty()).or_else(|| {
                    std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                });
            let cors_origin = match cors_allow_origin.as_deref().map(str::trim) {
                None => Some("*".to_string()),
                Some("") | Some("none") | Some("NONE") => None,
                Some(v) => Some(v.to_string()),
            };
            let media_policy = onecat_serve::MediaSecurityPolicy::with_allowed_dirs(
                allowed_local_media_path,
                allow_private_media_urls,
            );
            let engine = Arc::new(OnecatEngine::start_with_scheduler_config(
                cfg,
                sched_policy,
            )?);
            for (lora_name, lora_path) in &startup_loras {
                let info = engine.load_lora_adapter(lora_name, lora_path)?;
                tracing::info!(
                    lora_name = %info.name,
                    slot_id = info.slot_id,
                    rank = info.rank,
                    alpha = info.alpha,
                    path = %lora_path.display(),
                    "loaded startup LoRA adapter"
                );
            }
            let observed_mhz = engine.plan().min_observed_sm_clock_mhz;
            if min_sm_clock.is_none() && observed_mhz > 0 && observed_mhz < 1200 {
                tracing::warn!(
                    observed_sm_clock_mhz = observed_mhz,
                    "GPU SM clock is {} MHz (idle P8 state or power cap); for peak low-latency serving run: sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc 1380,1530",
                    observed_mhz
                );
            }
            let ops_cfg = onecat_serve::ServeOpsConfig {
                api_key: api_key.filter(|s| !s.trim().is_empty()),
                max_body_bytes: max_body_mb.max(1).saturating_mul(1024 * 1024),
                max_queue_depth: max_queue_depth.max(1),
                request_timeout_secs: request_timeout_s.max(1),
                otel_endpoint: resolved_otel_endpoint,
                default_max_tokens: default_max_tokens.filter(|&n| n > 0),
                default_greedy,
                force_include_usage,
                default_chat_template_kwargs,
                cors_allow_origin: cors_origin,
                media_policy,
                pd_prefill_peers: pd_prefill,
                pd_min_prompt_tokens: pd_min_prompt,
                audio_bridge: audio.into_bridge_config(),
                ..onecat_serve::ServeOpsConfig::default()
            };
            let reserved_port = reserved_port.context("only stage 0 serves HTTP")?;
            onecat_serve::serve_with_ops(engine, reserved_port, ops_cfg).await
        }
        Commands::Router {
            workers,
            prefill,
            decode,
            host,
            port,
            api_key,
            tokenizer,
            health_interval_secs,
            balance_threshold,
            max_body_mb,
            request_timeout_s,
        } => {
            let router_cfg = onecat_serve::RouterConfig {
                workers,
                prefill_workers: prefill,
                decode_workers: decode,
                host,
                port,
                api_key: api_key.filter(|s| !s.trim().is_empty()),
                tokenizer_path: tokenizer,
                health_interval_secs,
                balance_threshold,
                max_body_bytes: max_body_mb.max(1).saturating_mul(1024 * 1024),
                request_timeout_secs: request_timeout_s.max(1),
                ..onecat_serve::RouterConfig::default()
            };
            onecat_serve::router::serve_router(router_cfg).await
        }
    }
}
