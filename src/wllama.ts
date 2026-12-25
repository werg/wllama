import { ProxyToWorker, type WllamaWorkerResources } from './worker';
import {
  absoluteUrl,
  canUseAsyncFileRead,
  cbToAsyncIter,
  checkEnvironmentCompatible,
  isFirefox,
  isString,
  isSupportJSPI,
  isSupportMultiThread,
  isSupportWebGPU,
  MMPROJ_FILE_NAME,
  needCompat,
  prepareBlobs,
  padDigits,
} from './utils';
import CacheManager, { type DownloadOptions } from './cache-manager';
import { ModelManager, Model, type ModelSource } from './model-manager';
import type {
  GlueMsgCancelRes,
  GlueMsgCompletionRes,
  GlueMsgEmbeddingRes,
  GlueMsgRerankRes,
  GlueMsgSystemoneRes,
  GlueMsgScoreRes,
  GlueMsgSlotsRes,
  GlueMsgNativeStateRes,
  GlueMsgNeuraleseInfoRes,
  GlueMsgNativeStateWriteTextRes,
  GlueMsgNativeStateCaptureRes,
  GlueMsgPositionMemoryRes,
  GlueMsgApplyTemplateRes,
  GlueMsgGetResultRes,
  GlueMsgLoadRes,
  GlueMsgTestBackendOpsRes,
} from './glue/messages';
import { LIBLLAMA_VERSION } from './workers-code/generated';
import type {
  LoadedContextInfo,
  LoadModelParams,
  StreamParams,
} from './types/types';
import type {
  ChatCompletionChunk,
  ChatCompletionParams,
  ChatCompletionResponse,
  ChatCompletionUserMessage,
  CreateEmbeddingResponse,
  EmbeddingCreateParams,
  RawCompletionChunk,
  RawCompletionParams,
  RawCompletionResponse,
  RerankParams,
  RerankResponse,
  SystemOneParams,
  SystemOneResponse,
  NatlangScoreParams,
  NatlangScoreResponse,
} from './types/oai-compat';
import { LogLevel } from './types/types';
import { getHFModelSource, type HuggingFaceParams } from './huggingface';
import { WasmCompatFromCDN } from './wasm-from-cdn';

export interface WllamaLogger {
  debug: typeof console.debug;
  log: typeof console.log;
  warn: typeof console.warn;
  error: typeof console.error;
}

// TODO: bring back useCache
export interface WllamaConfig {
  /**
   * If true, suppress all log messages from native CPP code
   */
  suppressNativeLog?: boolean;
  /**
   * Custom logger functions
   */
  logger?: WllamaLogger;
  /**
   * Maximum number of parallel files to be downloaded
   *
   * Default: parallelDownloads = 3
   */
  parallelDownloads?: number;
  /**
   * Allow offline mode. If true, the model will be loaded from cache if it's available.
   *
   * Default: allowOffline = false
   */
  allowOffline?: boolean;
  /**
   * Custom cache manager (only for advanced usage)
   */
  cacheManager?: CacheManager;
  /**
   * Custom model manager (only for advanced usage)
   */
  modelManager?: ModelManager;
}

export interface WllamaChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface AssetsPathConfig {
  default: string;
  'single-thread/wllama.wasm'?: string; // deprecated, use "default" instead
  'multi-thread/wllama.wasm'?: string; // deprecated, use "default" instead
}

export interface ModelMetadata {
  hparams: {
    nVocab: number;
    nCtxTrain: number;
    nEmbd: number;
    nLayer: number;
  };
  meta: Record<string, string>;
}

/**
 * Logger preset with debug messages suppressed
 */
export const LoggerWithoutDebug = {
  ...console,
  debug: () => {},
};

export type WllamaErrorType =
  | 'model_not_loaded'
  | 'download_error'
  | 'load_error'
  | 'kv_cache_full'
  | 'unknown_error'
  | 'inference_error';

export class WllamaError extends Error {
  type: WllamaErrorType;
  constructor(message: string, type: WllamaErrorType = 'unknown_error') {
    super(message);
    this.type = type;
  }
}

/**
 * AbortError is thrown when the user wants to abort the current operation.
 * This is equivalent to AbortError in Fetch API.
 */
export class WllamaAbortError extends Error {
  override name: string = 'AbortError';
  constructor() {
    super('Operation aborted');
  }
}

/**
 * RuntimeError is thrown when there is an error in the WASM runtime, such as stack overflow, OOM, etc.
 * Stack trace of the error in the WASM runtime can be included in the error object for debugging purpose.
 */
export class WllamaRuntimeError extends Error {
  override name: string = 'RuntimeError';
  override stack: string;
  constructor(message: string, stack: string) {
    super(message);
    this.stack = stack;
  }
}

/**
 * Set compatibility options for Wllama.
 * By default, these are set to URL of the latest builds on CDN, which requires internet to download. If you want to use local assets or have your own CDN, follow the instruction from @wllama/wllama-compat package.
 */
export interface WllamaCompat {
  worker: string | { code: string };
  wasm: string;
}

export interface NeuraleseInfo {
  dialects: string[];
  width: number;
  context: number;
  stream: boolean;
  grad: boolean;
  server: string;
  'native.images'?: boolean;
  vision_bridge?: {
    mmproj_loaded?: boolean;
    visual_lora_loaded?: boolean;
    [key: string]: unknown;
  };
  native?: {
    shared_basis_lora?: boolean;
    images?: boolean;
    visual_lora?: boolean;
    [key: string]: unknown;
  };
  position_memory?: Record<string, unknown>;
  native_state: {
    enabled: boolean;
    format?: string;
    consumption_modes?: string[];
    architecture?: string;
    checkpoint_sha256?: string;
    tokenizer_fingerprint?: string;
    embedding_weight_sha256?: string;
    production?: boolean;
    role_marker_ids?: number[];
  };
  capabilities: string[];
  [key: string]: unknown;
}

export interface NativeStateWriteTextRequest {
  text: string;
  type?: string;
  messages?: unknown[];
  tools?: unknown[];
  prompt_token_ids?: number[];
  prompt_segments?: unknown[];
  reply_token_ids?: number[];
  chat_template_kwargs?: Record<string, unknown>;
}

export interface NativeStateCaptureRequest {
  prompt_token_ids?: number[];
  prompt_segments?: unknown[];
  reply_token_ids?: number[];
  messages?: unknown[];
  tools?: unknown[];
  text?: string;
  reasoning?: string;
  chat_template_kwargs?: Record<string, unknown>;
  select?: string;
  type?: string;
}

export interface NativeStateWriteResult {
  id: string;
  state: Uint8Array;
  meta: Record<string, unknown>;
  source_text: string;
  source_text_sha256: string;
  source_capture: Record<string, unknown>;
}

export class Wllama {
  // The CacheManager and ModelManager are singleton, can be accessed by user
  public cacheManager: CacheManager;
  public modelManager: ModelManager;
  /** Feature detection: `loraBlobs` means `lora_adapters` accepts GGUF blobs, `nativeStates` means `native_states` loads natlang native state spans, `natlangScore` means `createNatlangScore` is available, `slotState` means `saveSlot` / `restoreSlot` / `eraseSlot` / `applyTemplate` are available and completions accept `id_slot`, `nativeStateStore` means `putNativeState` / `getNativeState` are available, `nativeStateWrite` means `writeTextNativeState` / `captureNativeState` are available, `neuraleseInfo` means `getNeuraleseInfo` is available, `sharedBasisLora` means `shared_basis_adapters` and per-request `shared_basis_cores` are available, `positionMemory` means `position_memory`, `loadPositionMemory`, `setPositionMemoryEnabled` and `x_natlang_position_memory` are available. */
  public readonly capabilities = {
    loraBlobs: true,
    nativeStates: true,
    natlangScore: true,
    slotState: true,
    nativeStateStore: true,
    nativeStateWrite: true,
    neuraleseInfo: true,
    sharedBasisLora: true,
    positionMemory: true,
    images: true,
    mmproj: true,
    visualLora: true,
  } as const;

  private slotFileId = 0;

  private compat: WllamaCompat | null = null;

  private proxy: ProxyToWorker = null as any;
  private config: WllamaConfig;
  private pathConfig: AssetsPathConfig;
  private useMultiThread: boolean = false;
  private nbThreads: number = 1;
  private useEmbeddings: boolean = false;
  private useRerank: boolean = false;
  // available when loaded
  private loadedContextInfo: LoadedContextInfo = null as any;
  private seed: number | undefined = undefined;
  private bosToken: number = -1;
  private eosToken: number = -1;
  private eotToken: number = -1;
  private eogTokens: Set<number> = new Set();
  private addBosToken: boolean = false;
  private addEosToken: boolean = false;
  private mediaMarker?: string;
  private chatTemplate?: string;
  private metadata?: ModelMetadata;
  private hasEncoder: boolean = false;
  private decoderStartToken: number = -1;

  // the defaults are also the server's own (default_template_kwargs_keys/vals at load, as JSON texts), which is what
  // scoring renders with; the overlay keeps them on chat requests, whose own kwargs win
  private chatTemplateKwargs: Record<string, any> = {};

  constructor(pathConfig: AssetsPathConfig, wllamaConfig: WllamaConfig = {}) {
    checkEnvironmentCompatible();
    if (!pathConfig) throw new WllamaError('AssetsPathConfig is required');
    this.pathConfig = pathConfig;
    this.config = wllamaConfig;
    this.cacheManager = wllamaConfig.cacheManager ?? new CacheManager();
    this.modelManager =
      wllamaConfig.modelManager ??
      new ModelManager({
        cacheManager: this.cacheManager,
        logger: wllamaConfig.logger ?? console,
        parallelDownloads: wllamaConfig.parallelDownloads,
        allowOffline: wllamaConfig.allowOffline,
      });
    this.setCompat('default');
  }

  private logger() {
    return this.config.logger ?? console;
  }

  private checkModelLoaded() {
    if (!this.isModelLoaded()) {
      throw new WllamaError(
        'loadModel() is not yet called',
        'model_not_loaded'
      );
    }
  }

  /**
   * Get the libllama version string, e.g. "b6327-4d74393".
   *
   * @returns version string embedded at build time.
   */
  static getLibllamaVersion(): string {
    return LIBLLAMA_VERSION;
  }

  /**
   * Set compatibility options for Wllama.
   * @param compat Set to null to disable compatibility, or 'default' to use the default compat resources from CDN.
   * @param mode 'safari' by default; If set to 'firefox_safari', the compat mode will **also** be enabled on Firefox, which will significantly degrade the performance but allow using WebGPU on Firefox.
   */
  setCompat(
    compat: WllamaCompat | null | 'default',
    mode: 'safari' | 'firefox_safari' = 'safari'
  ) {
    if (mode === 'safari') {
      if (isFirefox()) {
        this.compat = null;
        return;
      }
    }
    this.compat = compat === 'default' ? WasmCompatFromCDN : compat;
  }

  /**
   * Check if the model is loaded via `loadModel()`
   */
  isModelLoaded(): boolean {
    return !!this.proxy && !!this.metadata;
  }

  /**
   * Get token ID associated to BOS (begin of sentence) token.
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns -1 if the model is not loaded.
   */
  getBOS(): number {
    return this.bosToken;
  }

  /**
   * Get token ID associated to EOS (end of sentence) token.
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns -1 if the model is not loaded.
   */
  getEOS(): number {
    return this.eosToken;
  }

  /**
   * Get token ID associated to EOT (end of turn) token.
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns -1 if the model is not loaded.
   */
  getEOT(): number {
    return this.eotToken;
  }

  /**
   * Check if a given token is end-of-generation token (e.g. EOS, EOT, etc.)
   *
   * @param token the token ID to be checked
   * @returns true if the token is EOS, EOT, or any other end-of-generation tokens
   */
  isTokenEOG(token: number): boolean {
    return (
      token === this.eosToken ||
      token === this.eotToken ||
      this.eogTokens.has(token)
    );
  }

  /**
   * Get token ID associated to token used by decoder, to start generating output sequence(only usable for encoder-decoder architecture). In other words, encoder uses normal BOS and decoder uses this token.
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns -1 if the model is not loaded.
   */
  getDecoderStartToken(): number {
    return this.decoderStartToken;
  }

  /**
   * Get model hyper-parameters and metadata
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns ModelMetadata
   */
  getModelMetadata(): ModelMetadata {
    this.checkModelLoaded();
    return this.metadata!;
  }

  /**
   * Check if we're currently using multi-thread build.
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns true if multi-thread is used.
   */
  isMultithread(): boolean {
    this.checkModelLoaded();
    return this.useMultiThread;
  }

  /**
   * Get number of threads used in the current context.
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns number of threads
   */
  getNumThreads(): number {
    this.checkModelLoaded();
    return this.useMultiThread ? this.nbThreads : 1;
  }

  /**
   * Check if the current model uses encoder-decoder architecture
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns true if multi-thread is used.
   */
  isEncoderDecoderArchitecture(): boolean {
    this.checkModelLoaded();
    return this.hasEncoder;
  }

  /**
   * Must we add BOS token to the tokenized sequence?
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns true if BOS token must be added to the sequence
   */
  mustAddBosToken(): boolean {
    this.checkModelLoaded();
    return this.addBosToken;
  }

  /**
   * Must we add EOS token to the tokenized sequence?
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns true if EOS token must be added to the sequence
   */
  mustAddEosToken(): boolean {
    this.checkModelLoaded();
    return this.addEosToken;
  }

  /**
   * Get the jinja chat template comes with the model. It only available if the original model (before converting to gguf) has the template in `tokenizer_config.json`
   *
   * NOTE: This can only being used after `loadModel` is called.
   *
   * @returns the jinja template. null if there is no template in gguf
   */
  getChatTemplate(): string | null {
    this.checkModelLoaded();
    return this.chatTemplate ?? null;
  }

  /**
   * Check if WebGPU is supported by the current environment.
   * @returns true if WebGPU is supported
   */
  isSupportWebGPU(): boolean {
    return isSupportWebGPU();
  }

  /**
   * Load model from a given URL (or a list of URLs, in case the model is splitted into smaller files)
   * - If the model already been downloaded (via `downloadModel()`), then we will use the cached model
   * - Else, we download the model from internet
   * @param modelSourceOrURL
   * @param params
   */
  async loadModelFromUrl(
    modelSourceOrURL: ModelSource | string,
    params: LoadModelParams & DownloadOptions & { useCache?: boolean } = {}
  ): Promise<void> {
    const source: ModelSource = isString(modelSourceOrURL)
      ? ({ url: modelSourceOrURL } as ModelSource)
      : (modelSourceOrURL as ModelSource);
    const useCache = params.useCache ?? true;
    const model = useCache
      ? await this.modelManager.getModelOrDownload(source, params)
      : await this.modelManager.downloadModel(source, params);
    const blobs = await model.open();
    return await this.loadModel(blobs, params);
  }

  /**
   * Load model from a given Hugging Face model ID and file path.
   *
   * @param hfOptions
   * @param params
   */
  async loadModelFromHF(
    hfOptions: HuggingFaceParams,
    params: LoadModelParams & DownloadOptions & { useCache?: boolean } = {}
  ) {
    const source = await getHFModelSource(hfOptions);
    return await this.loadModelFromUrl(source, params);
  }

  /**
   * Load model from a given list of Blob.
   *
   * You can pass multiple buffers into the function (in case the model contains multiple shards).
   *
   * @param ggufBlobsOrModel Can be either list of Blobs (in case you use local file), or a Model object (in case you use ModelManager)
   * @param params LoadModelParams
   */
  async loadModel(
    ggufBlobsOrModel: Blob[] | Model,
    params: LoadModelParams = {}
  ): Promise<void> {
    const blobs: Blob[] =
      ggufBlobsOrModel instanceof Model
        ? await ggufBlobsOrModel.open()
        : [...(ggufBlobsOrModel as Blob[])]; // copy array
    if (blobs.some((b) => b.size === 0)) {
      throw new WllamaError(
        'Input model (or splits) must be non-empty Blob or File',
        'load_error'
      );
    }
    if (!this.pathConfig['default']) {
      throw new WllamaError(
        '"default" is missing from pathConfig',
        'load_error'
      );
    }

    if (this.proxy) {
      throw new WllamaError('Module is already initialized', 'load_error');
    }
    // detect if we can use multi-thread and webgpu
    const supportMultiThread = await isSupportMultiThread();
    const hwConccurency = Math.floor((navigator.hardwareConcurrency || 1) / 2);
    const nbThreads = params.n_threads ?? hwConccurency;
    this.nbThreads = nbThreads;
    this.useMultiThread = supportMultiThread && nbThreads > 1;

    // initialize the worker
    const workerResources = this.getWorkerResources();
    if (params.n_gpu_layers === 0) {
      // skip WebGPU device initialization when the user asks for CPU-only
      workerResources.noWebGPU = true;
    }
    this.proxy = new ProxyToWorker(
      workerResources,
      this.useMultiThread ? nbThreads : 0, // 0 means disable pthread
      this.config.suppressNativeLog ?? false,
      this.logger()
    );
    let logLevel = params.log_level ?? LogLevel.INFO;
    if (this.config.suppressNativeLog) {
      logLevel = 9999 as any;
    }

    const modelFiles = await prepareBlobs(blobs);
    // LoRA and native state blobs are separate files next to the model, never model shards
    const loraPaths: string[] = [];
    const sideFiles: { name: string; blob: Blob }[] = [];
    for (const [i, adapter] of (params.lora_adapters ?? []).entries()) {
      if (adapter.blob) {
        if (adapter.blob.size === 0) {
          throw new WllamaError(
            `LoRA adapter ${i} is an empty Blob`,
            'load_error'
          );
        }
        const name = `lora-${padDigits(i + 1, 5)}.gguf`;
        sideFiles.push({ name, blob: adapter.blob });
        loraPaths.push(`models/${name}`);
      } else if (adapter.path) {
        loraPaths.push(adapter.path);
      } else {
        throw new WllamaError(
          `LoRA adapter ${i} needs a path or a blob`,
          'load_error'
        );
      }
    }
    const sharedBasisPaths: string[] = [];
    for (const [i, basis] of (params.shared_basis_adapters ?? []).entries()) {
      if (basis.blob) {
        if (basis.blob.size === 0) {
          throw new WllamaError(
            `Shared-basis adapter ${i} is an empty Blob`,
            'load_error'
          );
        }
        const name = `shared-basis-${padDigits(i + 1, 5)}.gguf`;
        sideFiles.push({ name, blob: basis.blob });
        sharedBasisPaths.push(`models/${name}`);
      } else if (basis.path) {
        sharedBasisPaths.push(basis.path);
      } else {
        throw new WllamaError(
          `Shared-basis adapter ${i} needs a path or a blob`,
          'load_error'
        );
      }
    }
    let mmprojPath: string | undefined = modelFiles.mmproj
      ? `/models/${MMPROJ_FILE_NAME}`
      : undefined;
    if (params.mmproj) {
      if (params.mmproj.blob) {
        if (params.mmproj.blob.size === 0) {
          throw new WllamaError('mmproj is an empty Blob', 'load_error');
        }
        const name = modelFiles.mmproj ? 'mmproj-explicit.gguf' : MMPROJ_FILE_NAME;
        sideFiles.push({ name, blob: params.mmproj.blob });
        mmprojPath = `models/${name}`;
      } else if (params.mmproj.path) {
        mmprojPath = params.mmproj.path;
      } else {
        throw new WllamaError('mmproj needs a path or a blob', 'load_error');
      }
    }
    let visualLoraPath: string | undefined;
    if (params.visual_lora) {
      if (params.visual_lora.blob) {
        if (params.visual_lora.blob.size === 0) {
          throw new WllamaError('visual_lora is an empty Blob', 'load_error');
        }
        const name = 'visual-lora.gguf';
        sideFiles.push({ name, blob: params.visual_lora.blob });
        visualLoraPath = `models/${name}`;
      } else if (params.visual_lora.path) {
        visualLoraPath = params.visual_lora.path;
      } else {
        throw new WllamaError(
          'visual_lora needs a path or a blob',
          'load_error'
        );
      }
    }
    let positionMemoryPath: string | undefined;
    if (params.position_memory) {
      if (params.position_memory.blob) {
        if (params.position_memory.blob.size === 0) {
          throw new WllamaError(
            'Position-Memory bundle is an empty Blob',
            'load_error'
          );
        }
        const name = 'position-memory.gguf';
        sideFiles.push({ name, blob: params.position_memory.blob });
        positionMemoryPath = `models/${name}`;
      } else if (params.position_memory.path) {
        positionMemoryPath = params.position_memory.path;
      }
    }
    const statePaths: string[] = [];
    for (const [i, state] of (params.native_states ?? []).entries()) {
      if (state.blob) {
        if (state.blob.size === 0) {
          throw new WllamaError(
            `Native state ${i} is an empty Blob`,
            'load_error'
          );
        }
        const name = `native-state-${padDigits(i + 1, 5)}.gguf`;
        sideFiles.push({ name, blob: state.blob });
        statePaths.push(`models/${name}`);
      } else if (state.path) {
        statePaths.push(state.path);
      } else {
        throw new WllamaError(
          `Native state ${i} needs a path or a blob`,
          'load_error'
        );
      }
    }
    await this.proxy.moduleInit([...modelFiles.all, ...sideFiles]);

    // run it
    this.logger().debug('Calling wllamaStart...');
    const startResult: any = await this.proxy.wllamaStart();
    if (!startResult.success) {
      throw new WllamaError(
        `Error while calling start function, result = ${startResult}`
      );
    }

    // load the model
    this.logger().debug('Loading model...');
    const loadResult: GlueMsgLoadRes = await this.proxy.wllamaAction('load', {
      _name: 'load_req',
      log_level: logLevel,
      // if async read is not supported, use mmap; refer to README-dev.md for more details
      use_mmap: !canUseAsyncFileRead(workerResources.compat),
      use_mlock: false,
      n_gpu_layers: params.n_gpu_layers ?? 99999,
      n_ctx: params.n_ctx ?? 1024,
      n_threads: this.useMultiThread ? nbThreads : 1,
      n_ctx_auto: false, // not supported for now
      mmproj_path: mmprojPath,
      model_paths: modelFiles.llm.map((f) => `models/${f.name}`),
      embeddings: params.embeddings,
      offload_kqv: params.offload_kqv,
      n_batch: params.n_batch,
      n_ubatch: params.n_ubatch,
      pooling_type: params.pooling_type as string,
      rope_scaling_type: params.rope_scaling_type as string,
      rope_freq_base: params.rope_freq_base,
      rope_freq_scale: params.rope_freq_scale,
      yarn_ext_factor: params.yarn_ext_factor,
      yarn_attn_factor: params.yarn_attn_factor,
      yarn_beta_fast: params.yarn_beta_fast,
      yarn_beta_slow: params.yarn_beta_slow,
      yarn_orig_ctx: params.yarn_orig_ctx,
      cache_type_k: params.cache_type_k as string,
      cache_type_v: params.cache_type_v as string,
      // with unified KV, all sequences share one n_ctx cache, so each request can still use the full context
      n_parallel: params.n_parallel ?? 4,
      kv_unified: params.kv_unified ?? true,
      flash_attn: params.flash_attn,
      swa_full: params.swa_full,
      chat_template: params.chat_template,
      jinja: params.jinja,
      reasoning: params.reasoning,
      image_min_tokens: params.image_min_tokens,
      image_max_tokens: params.image_max_tokens,
      warmup: params.warmup,
      no_kv_offload: params.no_kv_offload,
      mmproj_offload: params.mmproj_offload,
      cont_batching: params.cont_batching,
      n_keep: params.n_keep,
      ctx_shift: params.ctx_shift,
      cache_idle_slots: params.cache_idle_slots,
      n_cache_reuse: params.n_cache_reuse,
      lora_paths: params.lora_adapters ? loraPaths : undefined,
      lora_scales: params.lora_adapters?.map((a) => a.scale ?? 1.0),
      lora_init_without_apply: params.lora_init_without_apply,
      lora_per_sequence: params.lora_per_sequence,
      shared_basis_paths: sharedBasisPaths.length ? sharedBasisPaths : undefined,
      visual_lora_path: visualLoraPath,
      position_memory_path: positionMemoryPath,
      position_memory_scope: params.position_memory?.scope,
      position_memory_top_k: params.position_memory?.top_k,
      position_memory_threshold: params.position_memory?.threshold,
      native_state_paths: params.native_states ? statePaths : undefined,
      spec_draft_model: params.spec_draft_model,
      spec_draft_ngl: params.spec_draft_ngl,
      spec_draft_n_max: params.spec_draft_n_max,
      spec_draft_n_min: params.spec_draft_n_min,
      spec_draft_p_min: params.spec_draft_p_min,
      spec_draft_threads: params.spec_draft_threads,
      spec_draft_threads_batch: params.spec_draft_threads_batch,
      kv_overrides_keys: params.kv_overrides
        ? Object.keys(params.kv_overrides)
        : undefined,
      kv_overrides_vals: params.kv_overrides
        ? Object.values(params.kv_overrides)
        : undefined,
      // the server's own defaults too, so every request it renders gets them (natlang's /v1/natlang/score items as
      // well as chat), as llama-server's --chat-template-kwargs does; each value travels as its JSON text, which is
      // how the server stores them
      default_template_kwargs_keys: params.default_template_kwargs
        ? Object.keys(params.default_template_kwargs)
        : undefined,
      default_template_kwargs_vals: params.default_template_kwargs
        ? Object.values(params.default_template_kwargs).map((value) => JSON.stringify(value))
        : undefined,
      reasoning_budget_tokens: params.reasoning_budget_tokens,
      reasoning_budget_message: params.reasoning_budget_message,
      reasoning_format: params.reasoning_format,
      skip_chat_parsing: params.skip_chat_parsing,
      prefill_assistant: params.prefill_assistant,
    });
    const loadedCtxInfo: LoadedContextInfo & GlueMsgLoadRes = {
      ...loadResult,
      metadata: {},
    };
    for (let i = 0; i < loadResult.metadata_key.length; i++) {
      loadedCtxInfo.metadata[loadResult.metadata_key[i]] =
        loadResult.metadata_val[i];
    }
    this.seed = params.seed;
    this.bosToken = loadedCtxInfo.token_bos;
    this.eosToken = loadedCtxInfo.token_eos;
    this.eotToken = loadedCtxInfo.token_eot;
    this.useEmbeddings = !!params.embeddings;
    this.useRerank = params.pooling_type == 'rank';
    this.metadata = {
      hparams: {
        nVocab: loadedCtxInfo.n_vocab,
        nCtxTrain: loadedCtxInfo.n_ctx_train,
        nEmbd: loadedCtxInfo.n_embd,
        nLayer: loadedCtxInfo.n_layer,
      },
      meta: loadedCtxInfo.metadata,
    };
    this.hasEncoder = !!loadedCtxInfo.has_encoder;
    this.decoderStartToken = loadedCtxInfo.token_decoder_start;
    this.addBosToken = loadedCtxInfo.add_bos_token;
    this.addEosToken = loadedCtxInfo.add_eos_token;
    this.chatTemplate = loadedCtxInfo.metadata['tokenizer.chat_template'];
    this.loadedContextInfo = loadedCtxInfo;
    this.eogTokens = new Set(loadedCtxInfo.list_tokens_eog);
    this.mediaMarker = loadedCtxInfo.media_marker;
    this.chatTemplateKwargs = params.default_template_kwargs ?? {};
    this.logger().debug({ loadedCtxInfo });
  }

  getLoadedContextInfo(): LoadedContextInfo {
    this.checkModelLoaded();
    if (!this.loadedContextInfo) {
      throw new WllamaError('Loaded context info is not available');
    }
    // copy object
    return { ...this.loadedContextInfo };
  }

  //////////////////////////////////////////////
  // High level API

  /**
   * Calculate embedding vector for a given text.
   * By default, BOS and EOS tokens will be added automatically. You can use the "skipBOS" and "skipEOS" option to disable it.
   * @param options OAI-compatible embedding creation options
   * @returns OAI-compatible embedding response
   */
  async createEmbedding(
    options: EmbeddingCreateParams
  ): Promise<CreateEmbeddingResponse> {
    this.checkModelLoaded();

    if (!this.useEmbeddings) {
      throw new WllamaError(
        'Embeddings is not enabled. Please set it via LoadModelParams.embeddings'
      );
    }

    const result = await this.proxy.wllamaAction<GlueMsgEmbeddingRes>(
      'embedding',
      {
        _name: 'embd_req',
        data_json: JSON.stringify(options),
        files: [], // TODO: support file input
      }
    );

    if (!result.success) {
      throw new WllamaError(
        'Model failed to start inference',
        'inference_error'
      );
    }

    return await this.getResponse(options as any, false, result.req_id);
  }

  /**
   * Rerank a list of documents against a query.
   * Requires the model to be loaded with embeddings: true and pooling_type: 'rank'.
   * @param options Reranking options (query, documents, top_n)
   * @returns Reranking response with relevance scores sorted highest first
   */
  async createRerank(options: RerankParams): Promise<RerankResponse> {
    this.checkModelLoaded();

    if (!this.useEmbeddings || !this.useRerank) {
      throw new WllamaError(
        'Rerank is not enabled. Please set it via LoadModelParams: embeddings = true and pooling_type = rank'
      );
    }

    const top_n = options.top_n ?? options.documents.length;
    let totalTokens = 0;
    const rawResults: Array<{ index: number; score: number }> = [];

    for (let i = 0; i < options.documents.length; i++) {
      const result = await this.proxy.wllamaAction<GlueMsgRerankRes>('rerank', {
        _name: 'rrnk_req',
        data_json: JSON.stringify({
          query: options.query,
          document: options.documents[i],
        }),
      });

      if (!result.success) {
        throw new WllamaError(
          'Model failed to start reranking',
          'inference_error'
        );
      }

      const { score, tokens_evaluated } = await this.getSingleResult<{
        score: number;
        tokens_evaluated: number;
      }>(result.req_id, 'reranking');
      totalTokens += tokens_evaluated;
      rawResults.push({ index: i, score });
    }

    rawResults.sort((a, b) => b.score - a.score);
    return {
      model: this.getModelMetadata().meta['general.name'] ?? '',
      object: 'list',
      usage: { prompt_tokens: totalTokens, total_tokens: totalTokens },
      results: rawResults.slice(0, top_n).map(({ index, score }) => ({
        index,
        relevance_score: score,
      })),
    };
  }

  /**
   * Answer typed questions about a state, using a decision model (TypeSafe-compatible System One API).
   * Image input is not supported yet.
   * @param options The state and the questions
   * @returns The answer of each question
   */
  async createSystemOne(options: SystemOneParams): Promise<SystemOneResponse> {
    this.checkModelLoaded();

    const result = await this.proxy.wllamaAction<GlueMsgSystemoneRes>(
      'systemone',
      {
        _name: 'sys1_req',
        data_json: JSON.stringify(options),
      }
    );

    if (!result.success) {
      throw new WllamaError(
        'Model failed to start systemone',
        'inference_error'
      );
    }

    return await this.getSingleResult<SystemOneResponse>(
      result.req_id,
      'systemone'
    );
  }

  /**
   * Score candidate replies to chat messages (natlang decision readout): the log-probability of each reply as the closed final assistant message, summed over its tokens after the chat prompt. The replies of an item share the prompt.
   * @param options The items to score
   * @returns Per item, the log-probability and token count of each reply, or the error of an item that could not be rendered
   */
  async createNatlangScore(
    options: NatlangScoreParams
  ): Promise<NatlangScoreResponse> {
    this.checkModelLoaded();

    const result = await this.proxy.wllamaAction<GlueMsgScoreRes>('score', {
      _name: 'scor_req',
      data_json: JSON.stringify(options),
    });

    if (!result.success) {
      throw new WllamaError('Model failed to start scoring', 'inference_error');
    }

    return await this.getSingleResult<NatlangScoreResponse>(
      result.req_id,
      'score'
    );
  }

  /**
   * Render chat messages (and tools) with the chat template, as the server's POST /apply-template does.
   * @param options OAI-compatible chat completion options (messages, tools, add_generation_prompt, ...)
   * @returns The prompt text
   */
  async applyTemplate(options: Record<string, unknown>): Promise<string> {
    this.checkModelLoaded();
    const result = await this.proxy.wllamaAction<GlueMsgApplyTemplateRes>(
      'apply_template',
      { _name: 'tmpl_req', data_json: JSON.stringify(options) }
    );
    if (!result.success) {
      throw new WllamaError('Failed to apply chat template', 'inference_error');
    }
    return result.prompt;
  }

  /**
   * Save the state of a slot (its KV cache, tokens and context checkpoints), as the server's POST /slots/:id?action=save does. The slot must be idle.
   * @param idSlot The slot
   * @returns The saved state, to give to `restoreSlot` of an engine with the same model, build and context settings
   */
  async saveSlot(
    idSlot: number
  ): Promise<{ state: Uint8Array; n_saved: number; n_written: number }> {
    const filename = `wllama-slot-${++this.slotFileId}.bin`;
    const res = await this.slotAction<{ n_saved: number; n_written: number }>(
      idSlot,
      'save',
      filename
    );
    const state = await this.proxy.slotFileRead(filename);
    return { state, n_saved: res.n_saved, n_written: res.n_written };
  }

  /**
   * Restore a slot from a state of `saveSlot`, as the server's POST /slots/:id?action=restore does. A state that does not fit leaves the slot empty and throws.
   * @param idSlot The slot
   * @param state The saved state
   * @returns The number of restored tokens and bytes read
   */
  async restoreSlot(
    idSlot: number,
    state: Uint8Array | Blob
  ): Promise<{ n_restored: number; n_read: number }> {
    const filename = `wllama-slot-${++this.slotFileId}.bin`;
    const data =
      state instanceof Uint8Array
        ? state
        : new Uint8Array(await state.arrayBuffer());
    await this.proxy.slotFileWrite(filename, data);
    try {
      return await this.slotAction(idSlot, 'restore', filename);
    } finally {
      await this.proxy.slotFileRemove(filename);
    }
  }

  /**
   * Clear the cached prompt of a slot, as the server's POST /slots/:id?action=erase does.
   * @param idSlot The slot
   */
  async eraseSlot(idSlot: number): Promise<{ n_erased: number }> {
    return await this.slotAction(idSlot, 'erase', '');
  }

  private async slotAction<T>(
    idSlot: number,
    action: 'save' | 'restore' | 'erase',
    filename: string
  ): Promise<T> {
    this.checkModelLoaded();
    const result = await this.proxy.wllamaAction<GlueMsgSlotsRes>('slots', {
      _name: 'slot_req',
      id_slot: idSlot,
      action,
      filename,
    });
    if (!result.success) {
      throw new WllamaError(`Failed to ${action} slot`, 'inference_error');
    }
    return await this.getSingleResult<T>(result.req_id, `slot ${action}`);
  }

  /**
   * Store a natlang native state (natlang's store-file format, natlang.native-state/1) after the model is loaded, as the
   * server's PUT /v1/neuralese/native-states/:id does: the bytes are verified (layout, finite values, content ID), kept as
   * received and, for a state of this model's identity, registered so prompts consume it exactly.
   * @param state The state's bytes
   * @param id The ID the state must have (its content ID); omit to accept any
   * @returns The consumption mode and the state's metadata ({id, ...metadata})
   */
  async putNativeState(
    state: Uint8Array | Blob,
    id = ''
  ): Promise<{ mode: string; meta: Record<string, unknown> }> {
    this.checkModelLoaded();
    const filename = `wllama-native-state-${++this.slotFileId}.nzs`;
    const data =
      state instanceof Uint8Array
        ? state
        : new Uint8Array(await state.arrayBuffer());
    await this.proxy.slotFileWrite(filename, data);
    try {
      const result = await this.proxy.wllamaAction<GlueMsgNativeStateRes>(
        'native_state',
        { _name: 'nsta_req', action: 'put', id, filename }
      );
      if (!result.success) {
        throw new WllamaError('Failed to put native state', 'inference_error');
      }
      return await this.getSingleResult(result.req_id, 'native state put');
    } finally {
      await this.proxy.slotFileRemove(filename);
    }
  }

  /**
   * Read a stored native state (one this engine produced, or one put or loaded), as the server's
   * GET /v1/neuralese/native-states/:id does: its bytes exactly as stored, natlang's store-file format.
   * @param id The state's ID
   * @returns The state's bytes and its metadata ({id, ...metadata})
   */
  async getNativeState(
    id: string
  ): Promise<{ state: Uint8Array; meta: Record<string, unknown> }> {
    this.checkModelLoaded();
    const filename = `wllama-native-state-${++this.slotFileId}.nzs`;
    const result = await this.proxy.wllamaAction<GlueMsgNativeStateRes>(
      'native_state',
      { _name: 'nsta_req', action: 'get', id, filename }
    );
    if (!result.success) {
      throw new WllamaError('Failed to get native state', 'inference_error');
    }
    const state = await this.proxy.slotFileRead(filename);
    return { state, meta: JSON.parse(result.meta_json) };
  }

  /**
   * Read this engine's `/v1/neuralese/info` metadata (native_state identity, role_marker_ids, capabilities).
   */
  async getNeuraleseInfo(): Promise<NeuraleseInfo> {
    this.checkModelLoaded();
    const result = await this.proxy.wllamaAction<GlueMsgNeuraleseInfoRes>(
      'neuralese_info',
      { _name: 'ninf_req' }
    );
    if (!result.success) {
      throw new WllamaError('Failed to read neuralese info', 'inference_error');
    }
    return this.jsonDecode(result.data_json);
  }

  /**
   * Force supplied text through the model's native producer adapter (as POST /v1/neuralese/native-states/write-text)
   * and return the stored state's ID, safetensors bytes, metadata and source capture receipt.
   */
  async writeTextNativeState(
    req: NativeStateWriteTextRequest
  ): Promise<NativeStateWriteResult> {
    this.checkModelLoaded();
    const payload =
      Object.keys(this.chatTemplateKwargs).length > 0 ||
      req.chat_template_kwargs
        ? {
            ...req,
            chat_template_kwargs: {
              ...this.chatTemplateKwargs,
              ...(req.chat_template_kwargs ?? {}),
            },
          }
        : req;
    const result =
      await this.proxy.wllamaAction<GlueMsgNativeStateWriteTextRes>(
        'native_state_write_text',
        { _name: 'nswt_req', data_json: JSON.stringify(payload) }
      );
    if (!result.success) {
      throw new WllamaError(
        'Failed to start native state text write',
        'inference_error'
      );
    }
    const produced = await this.getSingleResult<{
      id: string;
      native_state: Record<string, unknown>;
      source_text: string;
      source_text_sha256: string;
      source_capture: Record<string, unknown>;
    }>(result.req_id, 'native state write-text');
    const { state } = await this.getNativeState(produced.id);
    return {
      id: produced.id,
      state,
      meta: produced.native_state,
      source_text: produced.source_text,
      source_text_sha256: produced.source_text_sha256,
      source_capture: produced.source_capture,
    };
  }

  /**
   * Capture a sampled reply span (or selected substring) in its own context (as POST /v1/neuralese/native-states/capture)
   * and return the stored state's ID, safetensors bytes, metadata and source capture receipt.
   */
  async captureNativeState(
    req: NativeStateCaptureRequest
  ): Promise<NativeStateWriteResult> {
    this.checkModelLoaded();
    const payload =
      Object.keys(this.chatTemplateKwargs).length > 0 ||
      req.chat_template_kwargs
        ? {
            ...req,
            chat_template_kwargs: {
              ...this.chatTemplateKwargs,
              ...(req.chat_template_kwargs ?? {}),
            },
          }
        : req;
    const result = await this.proxy.wllamaAction<GlueMsgNativeStateCaptureRes>(
      'native_state_capture',
      { _name: 'nscp_req', data_json: JSON.stringify(payload) }
    );
    if (!result.success) {
      throw new WllamaError(
        'Failed to start native state capture',
        'inference_error'
      );
    }
    const produced = await this.getSingleResult<{
      id: string;
      native_state: Record<string, unknown>;
      source_text: string;
      source_text_sha256: string;
      source_capture: Record<string, unknown>;
    }>(result.req_id, 'native state capture');
    const { state } = await this.getNativeState(produced.id);
    return {
      id: produced.id,
      state,
      meta: produced.native_state,
      source_text: produced.source_text,
      source_text_sha256: produced.source_text_sha256,
      source_capture: produced.source_capture,
    };
  }

  /**
   * Stage a Shared-Basis LoRA core file (`.safetensors` or `.gguf`) into the in-memory WASM filesystem
   * and return its virtual path for passing in `x_natlang_adapters` / `lora` `shared_basis_cores`.
   */
  async putSharedBasisCore(
    coreBytes: Uint8Array | Blob,
    filename?: string
  ): Promise<string> {
    this.checkModelLoaded();
    const bytes =
      coreBytes instanceof Uint8Array
        ? coreBytes
        : new Uint8Array(await coreBytes.arrayBuffer());
    const name = filename ?? `sb-core-${++this.slotFileId}.safetensors`;
    await this.proxy.slotFileWrite(name, bytes);
    return `/slots/${name}`;
  }

  /**
   * Load (or replace) a Position-Memory GGUF artifact bundle dynamically after model load.
   * Pass `null` to detach Position-Memory. Returns the live `position_memory` health payload or `null`.
   */
  async loadPositionMemory(
    source: Uint8Array | Blob | string | null,
    opts?: { scope?: string; top_k?: number; threshold?: number }
  ): Promise<Record<string, unknown> | null> {
    this.checkModelLoaded();
    let path = '';
    if (typeof source === 'string') {
      path = source;
    } else if (source !== null) {
      const bytes =
        source instanceof Uint8Array
          ? source
          : new Uint8Array(await source.arrayBuffer());
      const name = `position-memory-${++this.slotFileId}.gguf`;
      await this.proxy.slotFileWrite(name, bytes);
      path = `/slots/${name}`;
    }
    const result = await this.proxy.wllamaAction<GlueMsgPositionMemoryRes>(
      'position_memory',
      {
        _name: 'pmem_req',
        action: 'load',
        path,
        scope: opts?.scope,
        top_k: opts?.top_k,
        threshold: opts?.threshold,
      }
    );
    if (!result.success) {
      throw new WllamaError(
        'Failed to load Position-Memory bundle',
        'load_error'
      );
    }
    return this.jsonDecode(result.data_json);
  }

  /**
   * Toggle Position-Memory globally on/off for this loaded wllama instance.
   * Per-request overrides are also supported via `x_natlang_position_memory` on completions.
   */
  async setPositionMemoryEnabled(
    enabled: boolean
  ): Promise<Record<string, unknown> | null> {
    this.checkModelLoaded();
    const result = await this.proxy.wllamaAction<GlueMsgPositionMemoryRes>(
      'position_memory',
      {
        _name: 'pmem_req',
        action: 'set_enabled',
        enabled,
      }
    );
    if (!result.success) {
      throw new WllamaError(
        'Failed to toggle Position-Memory (is Position-Memory loaded?)',
        'inference_error'
      );
    }
    return this.jsonDecode(result.data_json);
  }

  /**
   * Make chat completion for a given chat messages.
   * @param options OAI-compatible chat completion options
   * @returns OAI-compatible chat completion response (only the final result when stream=false) or an async iterator of completion chunks (when stream=true)
   */
  async createChatCompletion(
    options: ChatCompletionParams & { stream?: false }
  ): Promise<ChatCompletionResponse>;
  async createChatCompletion(
    options: ChatCompletionParams & StreamParams<ChatCompletionChunk>
  ): Promise<void>;
  async createChatCompletion(
    options: ChatCompletionParams & { stream: true }
  ): Promise<AsyncIterable<ChatCompletionChunk>>;
  async createChatCompletion(
    options: ChatCompletionParams
  ): Promise<
    ChatCompletionResponse | void | AsyncIterable<ChatCompletionChunk>
  > {
    // first, try to overlay chatTemplateKwargs
    if (Object.keys(this.chatTemplateKwargs).length > 0) {
      options = {
        ...options,
        chat_template_kwargs: {
          ...this.chatTemplateKwargs,
          ...(options.chat_template_kwargs ?? {}),
        },
      };
    }

    // then, call the corresponding overloaded function
    if (options.stream && (options as any).onData) {
      await this.createCompletionImpl(options);
    } else if (options.stream) {
      return await this.createCompletionGenerator(options);
    } else {
      return await this.createCompletionImpl({ ...options, stream: false });
    }
  }

  /**
   * Make (raw) completion for a given text.
   * @param options OAI-compatible completion options
   * @returns OAI-compatible completion response (stream=false), void when done (stream=true + onData), or async iterator (stream=true, no onData)
   */
  async createCompletion(
    options: RawCompletionParams & { stream?: false }
  ): Promise<RawCompletionResponse>;
  async createCompletion(
    options: RawCompletionParams & StreamParams<RawCompletionChunk>
  ): Promise<void>;
  async createCompletion(
    options: RawCompletionParams & { stream: true }
  ): Promise<AsyncIterable<RawCompletionChunk>>;
  async createCompletion(
    options: RawCompletionParams
  ): Promise<RawCompletionResponse | void | AsyncIterable<RawCompletionChunk>> {
    if (options.stream && (options as any).onData) {
      await this.createCompletionImpl(options);
    } else if (options.stream) {
      return await this.createCompletionGenerator(options);
    } else {
      return await this.createCompletionImpl({ ...options, stream: false });
    }
  }

  /**
   * Private implementation of createCompletion
   */
  private async createCompletionImpl<TOpt, TChunk>(
    options: TOpt
  ): Promise<TChunk> {
    this.checkModelLoaded();

    const isStream = !!(options as any).stream;
    const isChat = !!(options as any).messages;
    const customOpt: any = {};
    if (this.seed !== undefined) {
      customOpt.seed = this.seed;
    }
    let files: ArrayBuffer[] = [];
    if (isChat) {
      const tmp = this.prepareMultimodalInput(
        options as any as ChatCompletionParams
      );
      options = tmp.params as any;
      files = tmp.files;
    }
    const result = await this.proxy.wllamaAction<GlueMsgCompletionRes>(
      'completion',
      {
        _name: 'cmpl_req',
        is_chat: isChat,
        data_json: JSON.stringify({ ...options, ...customOpt }),
        files: files.map((f) => new Uint8Array(f)),
      }
    );

    if (!result.success) {
      throw new WllamaError(
        'Model failed to start inference',
        'inference_error'
      );
    }

    return await this.getResponse(
      options as StreamParams<TChunk> & { abortSignal?: AbortSignal },
      isStream,
      result.req_id
    );
  }

  /**
   * Same with `createCompletion`, but returns an async iterator instead.
   * Only called when stream=true and no onData is provided.
   */
  private createCompletionGenerator<TOpt, TChunk>(
    options: TOpt
  ): Promise<AsyncIterable<TChunk>> {
    return new Promise((resolve) => {
      const createGenerator = cbToAsyncIter(
        (callback: (val?: TChunk, done?: boolean, err?: Error) => void) => {
          this.createCompletionImpl<TOpt, TChunk>({
            ...options,
            onData: (chunk: TChunk) => callback(chunk),
          })
            .then(() => callback(undefined, true))
            .catch((err) => callback(undefined, false, err));
        }
      );
      resolve(createGenerator());
    });
  }

  /**
   * Whether the currently loaded model supports a specific input modality (e.g. image or audio).
   * @param modality
   * @returns
   */
  supportInputModality(modality: 'image' | 'audio'): boolean {
    this.checkModelLoaded();
    if (modality === 'image') {
      return !!this.loadedContextInfo.has_image_input;
    } else if (modality === 'audio') {
      return !!this.loadedContextInfo.has_audio_input;
    } else {
      throw new WllamaError(
        'Unsupported modality: ' + modality,
        'unknown_error'
      );
    }
  }

  /**
   * Unload the model and free all memory.
   *
   * Note: This function will NOT crash if model is not yet loaded
   */
  async exit(): Promise<void> {
    await this.proxy?.wllamaExit();
    this.proxy = null as any;
  }

  /**
   * [FOR DEBUGGING ONLY] Run ggml backend ops tests without loading any model.
   *
   * Initializes the wasm runtime, executes `test-backend-ops` with the given args, then shuts down.
   *
   * For more info, please refer to guides/debug.md
   *
   * @param args Arguments forwarded to test-backend-ops (e.g. ["-o", "ADD"])
   * @returns retcode (0 = all tests passed) and success flag
   */
  async testBackendOps(
    args: string[] = []
  ): Promise<{ retcode: number; success: boolean }> {
    if (!this.pathConfig['default']) {
      throw new WllamaError(
        '"default" is missing from pathConfig',
        'load_error'
      );
    }

    if (!(await isSupportMultiThread())) {
      throw new WllamaError(
        'Multi-threading is required to run backend ops tests, but it is not supported in the current environment.'
      );
    }

    const tmpProxy = new ProxyToWorker(
      this.getWorkerResources(),
      0, // single-thread; no model needed
      this.config.suppressNativeLog ?? false,
      this.logger()
    );

    try {
      await tmpProxy.moduleInit([]);

      const startResult: any = await tmpProxy.wllamaStart();
      if (!startResult.success) {
        throw new WllamaError(
          `Error while calling start function, result = ${startResult}`
        );
      }

      const result = await tmpProxy.wllamaAction<GlueMsgTestBackendOpsRes>(
        'test_backend_ops',
        { _name: 'tbop_req', args: ['test-backend-ops', ...args] }
      );

      return { retcode: result.retcode, success: result.success };
    } finally {
      await tmpProxy.wllamaExit();
    }
  }

  //////////////////////////////////////////////
  // Low level API

  // TODO: add back

  /**
   * get debug info
   */
  async _getDebugInfo(): Promise<any> {
    this.checkModelLoaded();
    return await this.proxy.wllamaDebug();
  }

  //////////////////////////////////////////////
  // Utils

  private jsonDecode(data_json: string) {
    try {
      return JSON.parse(data_json);
    } catch (e) {
      this.logger().error('Failed to parse JSON:', data_json);
      throw new WllamaError('Failed to parse model output', 'inference_error');
    }
  }

  private decodeDataUrlBase64(url: string): ArrayBuffer {
    const comma = url.indexOf(',');
    const b64 = comma >= 0 ? url.slice(comma + 1) : url;
    if (typeof atob === 'function') {
      const bin = atob(b64);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) {
        out[i] = bin.charCodeAt(i);
      }
      return out.buffer;
    }
    const buf = (globalThis as any).Buffer.from(b64, 'base64');
    return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  }

  private prepareMultimodalInput(params: ChatCompletionParams): {
    params: ChatCompletionParams;
    files: ArrayBuffer[];
  } {
    const msg = params.messages;
    let hasRawBinaryMedia = false;
    for (const m of msg) {
      if (Array.isArray(m.content)) {
        for (const c of m.content) {
          if (c.type === 'image' || c.type === 'audio') {
            hasRawBinaryMedia = true;
            break;
          }
        }
      }
      if (hasRawBinaryMedia) break;
    }
    // Forward OpenAI `image_url` data-URL parts directly into server-context's `oaicompat_chat_params_parse` -> `mtmd`.
    if (!hasRawBinaryMedia) {
      return { params, files: [] };
    }

    const msgNew: typeof msg = [];
    const files: ArrayBuffer[] = [];
    for (const m of msg) {
      if (Array.isArray(m.content)) {
        const newContent: typeof m.content = [];
        for (const c of m.content) {
          if (c.type === 'text' || c.type === 'native_state') {
            // no transform for text content and native states
            newContent.push(c);
          } else if (c.type === 'image_url') {
            if (!this.mediaMarker) {
              throw new WllamaError(
                'Media marker is undefined',
                'inference_error'
              );
            }
            files.push(this.decodeDataUrlBase64(c.image_url.url));
            newContent.push({
              type: 'text',
              text: this.mediaMarker,
            });
          } else {
            // replace multimodal input with media marker
            if (!this.mediaMarker) {
              throw new WllamaError(
                'Media marker is undefined',
                'inference_error'
              );
            }
            files.push(c.data);
            newContent.push({
              type: 'text',
              text: this.mediaMarker,
            });
          }
        }
        msgNew.push({
          ...m,
          content: newContent,
        } as ChatCompletionUserMessage);
      } else {
        // no transform for non-typed content
        msgNew.push(m);
      }
    }
    return {
      params: {
        ...params,
        messages: msgNew,
      },
      files,
    };
  }

  // release the slot occupied by the request; cancelling an already-finished request is a no-op
  private async cancelRequest(reqId: number): Promise<void> {
    try {
      await this.proxy.wllamaAction<GlueMsgCancelRes>('cancel', {
        _name: 'cncl_req',
        req_id: reqId,
      });
    } catch (e) {
      this.logger().warn('Failed to cancel request', reqId, e);
    }
  }

  private async getSingleResult<T>(reqId: number, task: string): Promise<T> {
    let completed = false;
    try {
      while (true) {
        const chunk = await this.proxy.wllamaAction<GlueMsgGetResultRes>(
          'get_result',
          { _name: 'gres_req', req_id: reqId }
        );

        const jsonString = chunk.data_json;
        if (jsonString && jsonString.length > 0) {
          if (chunk.is_error) {
            const jsonData = this.jsonDecode(jsonString);
            throw new WllamaError(
              jsonData.message || `Unknown ${task} error`,
              'inference_error'
            );
          }
          completed = true;
          return this.jsonDecode(jsonString);
        }

        if (!chunk.has_more) {
          completed = true;
          break;
        }
      }

      throw new WllamaError(`No ${task} result received`, 'inference_error');
    } finally {
      if (!completed) {
        await this.cancelRequest(reqId);
      }
    }
  }

  private async getResponse(
    options: StreamParams<any> & { abortSignal?: AbortSignal },
    isStream: boolean,
    reqId: number
  ) {
    let finalResult: any = null;
    let completed = false;

    try {
      while (true) {
        if (options.abortSignal?.aborted) {
          throw new WllamaAbortError();
        }
        const result_chunk = await this.proxy.wllamaAction<GlueMsgGetResultRes>(
          'get_result',
          {
            _name: 'gres_req',
            req_id: reqId,
          }
        );

        const jsonString = result_chunk.data_json;
        if (!jsonString || jsonString.length === 0) {
          if (!result_chunk.has_more) {
            completed = true;
            break;
          } else {
            continue;
          }
        }

        if (jsonString == 'null') {
          continue; // this is the "is_begin = true" chunk on server side, we can ignore it
        }

        let jsonData = this.jsonDecode(jsonString);
        finalResult = jsonData;
        if (result_chunk.is_error) {
          this.logger().error('Model returned an error:', jsonData);
          throw new WllamaError(
            jsonData.message || 'Unknown inference error',
            'inference_error'
          );
        }

        if (isStream) {
          if (!Array.isArray(jsonData)) {
            jsonData = [jsonData];
          }

          for (const chunk of jsonData) {
            options.onData?.(chunk);
            finalResult = chunk;
          }
        }

        if (!result_chunk.has_more) {
          completed = true;
          break;
        }
      }
    } finally {
      // any exit before the final chunk (abort, decode error, onData throw) must free the slot
      if (!completed) {
        await this.cancelRequest(reqId);
      }
    }

    return finalResult;
  }

  getWorkerResources(): WllamaWorkerResources {
    const workerResources: WllamaWorkerResources = {
      wasmPath: absoluteUrl(this.pathConfig['default']),
      compat: false,
    };
    if (needCompat()) {
      if (!this.compat) {
        this.logger().warn(
          'Not using compat mode' +
            (isFirefox()
              ? ' (expected on Firefox - WebGPU will be disabled)'
              : '')
        );
      } else {
        const isUsingDefault =
          this.compat.worker === WasmCompatFromCDN.worker &&
          this.compat.wasm === WasmCompatFromCDN.wasm;
        if (isUsingDefault) {
          this.logger().warn(
            'Compatibility mode is activated, using resources from CDN. To use local resources, please refer to @wllama/wllama-compat package.'
          );
          this.logger().warn(
            'IMPORTANT: Performance will be significantly degraded in compatibility mode.'
          );
        }

        workerResources.wasmPath = absoluteUrl(this.compat.wasm);
        workerResources.jsPath = this.compat.worker;
        workerResources.compat = true;
      }
    }

    if (isFirefox()) {
      if (workerResources.compat) {
        this.logger().warn(
          'Using compat mode on Firefox, performance will be significantly degraded; Consider enabling "javascript.options.wasm_js_promise_integration" in "about:config".'
        );
      } else if (!isSupportJSPI()) {
        this.logger().warn(
          'WebGPU is disabled on Firefox due to missing JSPI support. Please consider enabling compat mode, or enabling "javascript.options.wasm_js_promise_integration" in "about:config".'
        );
      }
    }

    return workerResources;
  }
}
