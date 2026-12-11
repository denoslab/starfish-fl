"""BabelBrainFno: federated fine-tuning of tFUS-FNO on local BabelBrain samples.

Each round, every site trains on its own sample store, see ``store.py``,
starting from the current global model, and sends only the change in its
weights, the delta. The coordinator takes the sample-weighted mean of the
deltas, adds it to the global model, and publishes the result as the next
global model, if the evaluation gate accepts it. Round 1 starts from the
seed model. Artifacts are SF-01 safetensors files moved with SF-02
streamed transfer. Spec: babelbrain-docs/specs/starfish-work-items.md, SF-04.

No LLM calls in the BabelBrain path: agent hooks are never loaded, even if
the task config asks for them. Task logs are uploaded to the router, so
nothing here logs local paths.
"""

import glob
import json
import os
import re
import shutil
import tempfile

from starfish.controller.file import file_utils, transfer
from starfish.controller.file.artifact_io import ArtifactError, load_artifact, save_artifact
from starfish.controller.tasks.abstract_task import AbstractTask
from starfish.controller.tasks.babel_brain_fno import codec
from starfish.controller.tasks.babel_brain_fno import weights as W
from starfish.controller.tasks.babel_brain_fno.store import SampleStore, StoreError
from starfish.controller.tasks.data_source import BABELBRAIN_STORE, validate_data_source

TASK = 'BabelBrainFno'
DEFAULT_MIN_SAMPLES = 20
DEFAULT_MODEL_PACKAGE = 'standin'
DEFAULT_SEED_MODEL = 'init:0'
HASH_CACHE_NAME = os.path.join('babelbrain_fl', 'sha256_cache.json')
SEED_DIR_ENV = 'BABELBRAIN_FL_SEED_DIR'
_SEED_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,100}$')


class TaskError(Exception):
    """A problem that fails this site's step of the round, with a message for the log."""


def load_model_package(name):
    """The model code: the pinned ``tfus_fno`` package, or the stand-in until it exists."""
    if name == 'standin':
        from starfish.controller.tasks.babel_brain_fno import standin
        return standin
    if name == 'tfus_fno':
        import tfus_fno
        return tfus_fno
    raise TaskError('unknown model_package {!r}'.format(name))


class BabelBrainFno(AbstractTask):
    """
    Config Parameters
    -----------------
    data_source : dict, required
        ``{"type": "babelbrain_store", "bucket_hz": 250000}``. The store
        location comes from the site's ``BABELBRAIN_FL_STORE``.
    model_package : str, default "standin"
        ``standin`` or ``tfus_fno``.
    seed_model_version : str, default "init:0"
        ``init:<seed>`` starts every site from the same random init. Any
        other value names ``<value>.safetensors`` in the site's own
        ``BABELBRAIN_FL_SEED_DIR``; ``seed_model_sha256`` pins its hash.
    local_epochs, batch_size, grad_accum, lr, weight_decay, amp,
    grad_checkpointing, clip_norm, device, seed : training settings
    curriculum : list
        ``{"from_round", "h1_weight", "pde_weight"}`` stages; FL rounds
        replace the paper's epochs.
    min_samples : int, default 20
        Refuse to train with fewer local train samples than this.
    compression : dict, default {"method": "none"}
        How deltas travel, SF-07: ``none``, ``fp16``, ``int8`` or ``topk``
        with share ``k``. See ``codec.py``.
    trainable : list of str, optional
        Parameter name prefixes to fine-tune; all others stay frozen and
        are not sent. Depends on T9.
    aggregation : dict, optional
        Robust aggregation, SF-11: ``clip_norm`` scales down longer deltas,
        ``screen_factor`` excludes a delta whose norm is more than that many
        times the median, from three sites up. Non-finite deltas are always
        excluded.
    fedprox_mu : float, default 0
        Weight of the FedProx proximal term in local training.
    """

    agents_allowed = False

    def __init__(self, run):
        super().__init__(run)
        self.train_records = []
        self.val_records = []
        self._global = None
        self._eval_report = None

    # ── config and locations ────────────────────────────────────────────────

    def _config(self):
        return self.tasks[self.cur_seq - 1].get('config', {})

    def _round(self):
        return int(self.get_round())

    def bucket_hz(self):
        return int(self._config()['data_source']['bucket_hz'])

    def package_name(self):
        return self._config().get('model_package', DEFAULT_MODEL_PACKAGE)

    def package(self):
        return load_model_package(self.package_name())

    def global_version(self, task_round):
        return '{}-{}k-p{}-b{}-t{}-r{}'.format(
            self.package_name(), self.bucket_hz() // 1000, self.project_id, self.batch_id,
            self.cur_seq, task_round)

    def _start_path(self):
        """This round's starting global model, kept on disk for training and aggregation."""
        return file_utils.gen_url(self.run_id, self.cur_seq, self._round(), 'global-start')

    def _mid_path(self):
        return file_utils.gen_binary_mid_artifacts_url(self.run_id, self.cur_seq, self._round())

    def _global_out_path(self):
        return file_utils.gen_binary_artifacts_url(self.run_id, self.cur_seq, self._round())

    def _residual_path(self):
        """topk error feedback, local to this site and kept across the rounds of a batch."""
        return os.path.join(file_utils.base_folder, 'babelbrain_fl', 'residual-p{}-b{}-t{}'.format(
            self.project_id, self.batch_id, self.cur_seq))

    def _mids_dir(self):
        return os.path.join(file_utils.gen_all_mid_artifacts_url(self.project_id, self.batch_id),
                            'bbfno', str(self.cur_seq), str(self._round()))

    # ── metadata ────────────────────────────────────────────────────────────

    def _meta(self, kind, model_version, n_samples, metrics, complex_keys, **extra):
        meta = {
            'task': TASK, 'kind': kind, 'model_version': model_version,
            'n_samples': int(n_samples), 'round': self._round(), 'metrics': metrics,
            'arch_hash': self.package().ARCH_HASH, 'model_package': self.package_name(),
            'bucket_hz': self.bucket_hz(), 'complex_keys': list(complex_keys),
        }
        meta.update(extra)
        return meta

    def _check_meta(self, meta, kind):
        expected = {'task': TASK, 'kind': kind, 'arch_hash': self.package().ARCH_HASH,
                    'model_package': self.package_name(), 'bucket_hz': self.bucket_hz()}
        for key, value in expected.items():
            if meta.get(key) != value:
                raise TaskError('{} artifact has {} {!r}, expected {!r}'.format(
                    kind, key, meta.get(key), value))

    # ── the global model ────────────────────────────────────────────────────

    def _fresh_arrays(self):
        model = self.package().build_model(self.bucket_hz())
        return W.state_to_arrays(model.state_dict())

    def _seed_arrays(self, seed):
        """
        ``(arrays, complex_keys)`` of the random seed model ``init:<seed>``, the same on every computer.

        PyTorch draws float32 random numbers through code that depends on the
        processor, and one seed gave other weights under AVX2 than under plain
        code, and others again on a Windows PC. Its float64 draws agree, so the
        model is built in float64 and each array is rounded to the dtype a
        normal build has.
        """
        import torch
        default = torch.get_default_dtype()
        torch.manual_seed(seed)
        torch.set_default_dtype(torch.float64)
        try:
            model = self.package().build_model(self.bucket_hz())
        finally:
            torch.set_default_dtype(default)
        arrays, complex_keys = W.state_to_arrays(model.state_dict())
        reference, _ = self._fresh_arrays()
        return {name: arr.astype(reference[name].dtype) if name in reference else arr
                for name, arr in arrays.items()}, complex_keys

    def _seed_global(self):
        version = self._config().get('seed_model_version', DEFAULT_SEED_MODEL)
        if version.startswith('init:'):
            arrays, complex_keys = self._seed_arrays(int(version[len('init:'):]))
            return arrays, {'model_version': version, 'complex_keys': complex_keys}
        # A pretrained seed from this site's own folder, never a path from config
        if not _SEED_NAME.match(version):
            raise TaskError('seed_model_version must be a plain name')
        seed_dir = os.getenv(SEED_DIR_ENV)
        if not seed_dir:
            raise TaskError('{} is not set on this site'.format(SEED_DIR_ENV))
        try:
            arrays, meta = load_artifact(os.path.join(seed_dir, version + '.safetensors'),
                                         expected_sha256=self._config().get('seed_model_sha256'),
                                         strict=False)
        except ArtifactError as e:
            raise TaskError('seed model {} unusable: {}'.format(
                version, str(e).split(': ', 1)[-1][:200]))
        reference, complex_keys = self._fresh_arrays()
        W.check_compatible(reference, arrays, 'seed model')
        return arrays, {'model_version': version, 'complex_keys': meta.get('complex_keys', complex_keys)}

    def _set_global(self, arrays, meta):
        self._global = (arrays, meta)
        save_artifact(self._start_path(), arrays, self._meta(
            'global', meta['model_version'], meta.get(
                'n_samples', 0), meta.get('metrics', {}),
            meta.get('complex_keys', [])))

    def current_global(self):
        """``(arrays, meta)`` of the global model this round starts from."""
        if self._global is None:
            arrays, meta = load_artifact(self._start_path())
            self._global = (arrays, meta)
        return self._global

    def _load_downloaded_global(self):
        """The previous global model that validate() fetched, read back from disk."""
        seq_no, round_no = self.get_previous_seq_and_round()
        folder = file_utils.downloaded_artifacts_url(
            self.run_id, seq_no, round_no)
        paths = glob.glob(os.path.join(folder, '*-artifacts'))
        if len(paths) != 1:
            raise TaskError('previous global model was not validated')
        arrays, meta = load_artifact(paths[0])
        self._check_meta(meta, 'global')
        return arrays, meta

    def validate(self) -> bool:
        """Round 1 passes; later rounds fetch and check the previous global model."""
        if self.is_first_round():
            return True
        seq_no, round_no = self.get_previous_seq_and_round()
        folder = file_utils.downloaded_artifacts_url(
            self.run_id, seq_no, round_no)
        try:
            shutil.rmtree(folder, ignore_errors=True)
            paths = transfer.download_all(
                self.run_id, 'artifacts', folder, seq_no, round_no)
            if len(paths) != 1:
                raise TaskError('expected one global model for round {}, found {}'.format(
                    round_no, len(paths)))
            arrays, meta = load_artifact(paths[0])
            self._check_meta(meta, 'global')
            W.check_compatible(self._fresh_arrays()[0], arrays, 'global model')
            self._global = (arrays, meta)
        except (transfer.TransferFailed, ArtifactError, TaskError, W.WeightsError) as e:
            self.logger.error('Previous global model rejected: {}'.format(e))
            return False
        self.logger.info('Round {} starts from global model {}'.format(
            self._round(), meta['model_version']))
        return True

    # ── preparing ───────────────────────────────────────────────────────────

    def open_store(self):
        """Open this site's store. The location never comes from task config."""
        cache_path = os.path.join(file_utils.base_folder, HASH_CACHE_NAME)
        return SampleStore.from_env(cache_path=cache_path, logger=self.logger)

    def _prepare_samples(self) -> bool:
        config = self._config()
        data_source = config.get('data_source')
        error = validate_data_source(data_source)
        if error is None and data_source.get('type') != BABELBRAIN_STORE:
            error = 'BabelBrainFno needs a {} data_source'.format(
                BABELBRAIN_STORE)
        if error:
            self.logger.error(error)
            return False
        bucket_hz = data_source['bucket_hz']
        min_samples = int(config.get('min_samples', DEFAULT_MIN_SAMPLES))
        try:
            store = self.open_store()
            self.train_records = store.samples(bucket_hz, 'train')
            self.val_records = store.samples(bucket_hz, 'val')
        except StoreError as e:
            self.logger.error('Sample store unavailable: {}'.format(e))
            return False
        self.logger.info('Sample store at {} Hz: {} train, {} val'.format(
            bucket_hz, len(self.train_records), len(self.val_records)))
        if len(self.train_records) < min_samples:
            self.logger.error('Only {} train samples, fewer than min_samples {}'.format(
                len(self.train_records), min_samples))
            return False
        return True

    def prepare_data(self) -> bool:
        if not self._prepare_samples():
            return False
        try:
            if self.is_first_round():
                arrays, meta = self._seed_global()
                self.logger.info(
                    'Round 1 starts from seed model {}'.format(meta['model_version']))
            else:
                if self._global is None:
                    try:
                        self._global = self._load_downloaded_global()
                    except TaskError:
                        # Not validated in this process, for example after a restart
                        if not self.validate():
                            raise TaskError(
                                'previous global model unavailable')
                arrays, meta = self._global
            self._set_global(arrays, meta)
        except (TaskError, ArtifactError, W.WeightsError, ImportError) as e:
            self.logger.error('Global model unavailable: {}'.format(e))
            return False
        return True

    # ── running ─────────────────────────────────────────────────────────────

    def training(self) -> bool:
        try:
            return self._train()
        except (TaskError, codec.CodecError) as e:
            self.logger.error('Training refused: {}'.format(e))
            return False
        except Exception as e:
            self.logger.error('Training failed: {}: {}'.format(
                e.__class__.__name__, e))
            return False

    def _train(self):
        import torch
        from torch.utils.data import DataLoader

        from starfish.controller.tasks.babel_brain_fno import training as T
        from starfish.controller.tasks.babel_brain_fno.sample_io import torch_dataset

        config, pkg, task_round = self._config(), self.package(), self._round()
        base, base_meta = self.current_global()
        device = T.pick_device(config.get('device', 'auto'))
        seed = int(config.get('seed', 0)) + 1000 * \
            task_round + int(self.run_id)
        torch.manual_seed(seed)

        model = pkg.build_model(self.bucket_hz(),
                                grad_checkpointing=bool(config.get('grad_checkpointing', False)))
        model.load_state_dict(W.arrays_to_state(
            base, base_meta.get('complex_keys', [])))
        trainable = self._apply_trainable(model)
        compression = codec.config(config.get('compression'))
        model.to(device)
        batch_size = int(config.get('batch_size', 1))
        train_loader = DataLoader(torch_dataset(self.train_records), batch_size=batch_size,
                                  shuffle=True, generator=torch.Generator().manual_seed(seed))
        stage = T.stage_weights(config.get('curriculum'), task_round)
        metrics = T.train_round(model, train_loader, pkg,
                                device, config, stage, self.logger)
        if self.val_records:
            val_loader = DataLoader(torch_dataset(
                self.val_records), batch_size=batch_size)
            metrics.update(T.evaluate(model, val_loader, pkg, device))
        metrics['stage'] = stage

        local, complex_keys = W.state_to_arrays(model.state_dict())
        update = W.delta(local, base)
        if trainable is not None:
            update = {name: v for name,
                      v in update.items() if name in trainable}
        encoded, codec_meta = self._encode(update, compression)
        metrics['raw_bytes'] = int(sum(v.nbytes for v in update.values()))
        metrics['delta_bytes'] = codec.nbytes(encoded)
        save_artifact(self._mid_path(), encoded, self._meta(
            'delta', '{}+run{}'.format(
                base_meta['model_version'], self.run_id),
            len(self.train_records), metrics, complex_keys,
            base_version=base_meta['model_version'], base_digest=W.digest(
                base),
            codec=codec_meta, trainable=sorted(trainable) if trainable is not None else None))
        self.logger.info(
            'Round {}: {} train samples, loss {:.5f}, val rel l2 {}, {} s per epoch, '
            'peak memory {:.0f} MB on {}'.format(
                task_round, len(self.train_records), metrics['train_loss'],
                '{:.4f}'.format(metrics['val_rel_l2']
                                ) if 'val_rel_l2' in metrics else 'n/a',
                metrics['epoch_seconds'], metrics['peak_memory_mb'], metrics['device']))
        return True

    def _apply_trainable(self, model):
        """Freeze every parameter outside the ``trainable`` prefixes; return the names kept."""
        prefixes = self._config().get('trainable')
        if not prefixes:
            return None
        if isinstance(prefixes, str) or not all(isinstance(p, str) and p for p in prefixes):
            raise TaskError(
                'trainable must be a list of parameter name prefixes')
        kept = set()
        for name, param in model.named_parameters():
            keep = any(name.startswith(prefix) for prefix in prefixes)
            param.requires_grad_(keep)
            if keep:
                kept.add(name)
        if not kept:
            raise TaskError('trainable matches no parameter of the model')
        self.logger.info('Fine-tuning {} of {} parameter tensors'.format(
            len(kept), len(list(model.parameters()))))
        return kept

    def _encode(self, update, compression):
        residual = None
        if compression['method'] == 'topk' and os.path.exists(self._residual_path()):
            try:
                residual, _ = load_artifact(self._residual_path())
            except ArtifactError:
                residual = None
        encoded, codec_meta, new_residual = codec.encode(
            update, compression, residual)
        if new_residual is not None:
            save_artifact(self._residual_path(), new_residual, self._meta(
                'residual', 'residual', 0, {}, []))
        return encoded, codec_meta

    # ── transfer ────────────────────────────────────────────────────────────

    def upload(self, is_artifact: bool) -> bool:
        """Stream this round's files to the router through SF-02."""
        task_round = self._round()
        try:
            if is_artifact:
                transfer.upload_file(self._global_out_path(), self.run_id, self.cur_seq,
                                     task_round, 'artifacts', name='artifacts')
                return True
            if os.path.exists(self._mid_path()):
                transfer.upload_file(self._mid_path(), self.run_id, self.cur_seq, task_round,
                                     'mid_artifacts', name='mid-artifacts')
            self._upload_logs(task_round)
            return True
        except (transfer.TransferFailed, OSError) as e:
            self.logger.error('Upload failed: {}'.format(e))
            return False

    def _upload_logs(self, task_round):
        logs = file_utils.gen_logs_url(self.run_id, self.cur_seq, task_round)
        if not logs or not os.path.exists(logs):
            return
        # The log grows while it uploads, so send a snapshot
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = os.path.join(tmp, 'logs.txt')
            shutil.copyfile(logs, snapshot)
            transfer.upload_file(snapshot, self.run_id, self.cur_seq, task_round, 'logs',
                                 name='logs.txt')

    def download_mid_artifacts(self) -> bool:
        """Coordinator: fetch every site's delta for this round."""
        folder = self._mids_dir()
        shutil.rmtree(folder, ignore_errors=True)
        try:
            paths = transfer.download_all(self.run_id, 'mid_artifacts', folder, self.cur_seq,
                                          self._round(), all_runs=True)
        except transfer.TransferFailed as e:
            self.logger.error('Downloading deltas failed: {}'.format(e))
            return False
        self.logger.info('Downloaded {} deltas'.format(len(paths)))
        return bool(paths)

    # ── aggregating ─────────────────────────────────────────────────────────

    def accept_candidate(self, candidate, metrics) -> bool:
        """Evaluation gate, SF-05: score current and candidate models on the eval store.

        Writes ``eval_report.json`` for the round, uploads it with the logs,
        and puts the scores of the model that stays current into ``metrics``.
        """
        from starfish.controller.tasks.babel_brain_fno import gate as G
        from starfish.controller.tasks.babel_brain_fno import training as T

        cfg = G.gate_config(self._config())
        if not cfg['enabled']:
            metrics['gate'] = 'disabled'
            self.logger.warning(
                'Evaluation gate disabled by config; candidate accepted unchecked')
            return True
        root = os.getenv(G.EVAL_STORE_ENV)
        if not root:
            raise TaskError('{} is not set on the coordinator; set it, or disable the gate '
                            'explicitly with "gate": {{"enabled": false}}'.format(G.EVAL_STORE_ENV))
        try:
            store = SampleStore(root, cache_path=os.path.join(
                file_utils.base_folder, 'babelbrain_fl', 'eval_sha256_cache.json'), logger=self.logger)
            records = store.samples(self.bucket_hz())
        except StoreError as e:
            raise TaskError('eval store unavailable: {}'.format(e))
        if not records:
            raise TaskError(
                'eval store has no samples at {} Hz'.format(self.bucket_hz()))

        digest = G.store_digest(records)
        base, base_meta = self.current_global()
        complex_keys = base_meta.get('complex_keys', [])
        pkg, device = self.package(), T.pick_device(
            self._config().get('device', 'auto'))
        cached = (base_meta.get('metrics') or {}).get('eval') or {}
        if cached.get('store_digest') == digest and \
                cached.get('model_version') == base_meta['model_version']:
            current, current_regions = cached['scores'], cached.get('regions')
        else:
            current, current_regions = G.evaluate(base, complex_keys, pkg,
                                                  self.bucket_hz(), records, device)
        scores, regions = G.evaluate(candidate, complex_keys, pkg,
                                     self.bucket_hz(), records, device)
        accepted, reasons = G.decide(scores, current, cfg)

        report = {
            'round': self._round(), 'bucket_hz': self.bucket_hz(), 'eval_samples': len(records),
            'store_digest': digest, 'current_model': base_meta['model_version'],
            'margins': {k: cfg[k] for k in cfg if k != 'enabled'},
            'current': current, 'candidate': scores, 'accepted': accepted, 'reasons': reasons,
            'region_breakdown': G.region_breakdown(current_regions, regions),
        }
        self._write_eval_report(report)
        self._eval_report = report
        metrics['eval'] = {'store_digest': digest,
                           'scores': scores if accepted else current,
                           'regions': regions if accepted else current_regions}
        self.logger.info('Gate: eval rel l2 {:.3f}% to {:.3f}%, peak distance {:.3f} to {:.3f} mm '
                         'on {} samples; {}'.format(
                             current['rel_l2_pct']['mean'], scores['rel_l2_pct']['mean'],
                             current['peak_distance_mm']['mean'], scores['peak_distance_mm']['mean'],
                             len(records), 'accepted' if accepted else 'rejected: ' + '; '.join(reasons)))
        return accepted

    def _write_eval_report(self, report):
        path = file_utils.gen_url(
            self.run_id, self.cur_seq, self._round(), 'eval_report.json')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        try:
            transfer.upload_file(path, self.run_id, self.cur_seq, self._round(), 'logs',
                                 name='eval_report.json')
        except transfer.TransferFailed as e:
            self.logger.warning(
                'Could not upload the eval report: {}'.format(e))

    def do_aggregate(self) -> bool:
        try:
            return self._aggregate()
        except (TaskError, ArtifactError, W.WeightsError, codec.CodecError) as e:
            self.logger.error('Aggregation failed: {}'.format(e))
            return False

    def _read_delta(self, path, task_round, base, base_digest):
        """Load, check and decode one site's delta, or raise TaskError saying why not."""
        tensors, meta = load_artifact(path)
        self._check_meta(meta, 'delta')
        if meta['round'] != task_round:
            raise TaskError('a delta is for round {}, not {}'.format(
                meta['round'], task_round))
        if meta.get('base_digest') != base_digest:
            raise TaskError(
                'a delta was trained from a different global model')
        try:
            return codec.decode(tensors, meta.get('codec'), base), meta
        except codec.CodecError as e:
            raise TaskError('a delta could not be decoded: {}'.format(e))

    def _aggregate(self):
        task_round = self._round()
        base, base_meta = self.current_global()
        base_digest = W.digest(base)
        paths = sorted(glob.glob(os.path.join(
            self._mids_dir(), '*-mid-artifacts')))
        minimum, _ = self.quorum_settings()
        if minimum is None:
            runs = self.fetch_runs() or []
            if runs and len(paths) != len(runs):
                raise TaskError('expected {} deltas, found {}'.format(
                    len(runs), len(paths)))
        elif len(paths) < minimum:
            raise TaskError('only {} deltas, fewer than min_participants {}'.format(
                len(paths), minimum))
        if not paths:
            raise TaskError('no deltas to aggregate')

        updates, sites, run_ids, excluded = [], [], [], []
        for path in paths:
            run_id = os.path.basename(path).split('-', 1)[0]
            try:
                update, meta = self._read_delta(
                    path, task_round, base, base_digest)
            except (TaskError, ArtifactError) as e:
                if minimum is None:
                    raise
                # Partial participation, SF-10: one bad site does not stop the round
                excluded.append((run_id, str(e)))
                continue
            updates.append((update, meta['n_samples']))
            sites.append(meta)
            run_ids.append(run_id)

        # Robust aggregation, SF-11: exclude bad deltas and clip the rest
        robust = self._config().get('aggregation') or {}
        kept, screened = W.screen(updates, robust.get(
            'clip_norm'), robust.get('screen_factor'))
        excluded += [(run_ids[index], reason) for index, reason in screened]
        for run_id, reason in excluded:
            self.logger.warning(
                'Excluded the delta of run {}: {}'.format(run_id, reason))
        if not kept:
            raise TaskError('every delta was excluded')
        if minimum is not None and len(kept) < minimum:
            raise TaskError('only {} usable deltas, fewer than min_participants {}'.format(
                len(kept), minimum))
        sites = [sites[index] for index, _, _ in kept]
        candidate = W.fedavg(base, [(update, n) for _, update, n in kept])

        metrics = {'sites': len(sites),
                   'train_samples': sum(m['n_samples'] for m in sites),
                   'delta_bytes': sum(m['metrics'].get('delta_bytes', 0) for m in sites),
                   'excluded': [{'run': run_id, 'reason': r} for run_id, r in excluded]}
        val = [(m['metrics'].get('val_rel_l2'), m['metrics'].get('val_ssim'),
                m['metrics'].get('val_samples', 0)) for m in sites]
        val = [v for v in val if v[0] is not None and v[2]]
        if val:
            n = sum(v[2] for v in val)
            metrics['site_val_rel_l2'] = sum(v[0] * v[2] for v in val) / n
            metrics['site_val_ssim'] = sum(v[1] * v[2] for v in val) / n

        accepted = self.accept_candidate(candidate, metrics)
        metrics['accepted'] = bool(accepted)
        if accepted:
            arrays, version = candidate, self.global_version(task_round)
        else:
            # The previous global model stays current
            arrays, version = base, base_meta['model_version']
        if isinstance(metrics.get('eval'), dict):
            metrics['eval']['model_version'] = version
        save_artifact(self._global_out_path(), arrays, self._meta(
            'global', version, metrics['train_samples'], metrics,
            base_meta.get('complex_keys', []), base_version=base_meta['model_version']))
        self.logger.info('Round {}: aggregated {} deltas, {} samples; global model {} {}'.format(
            task_round, len(sites), metrics['train_samples'], version,
            'accepted' if accepted else 'rejected by the gate, previous model kept'))
        if not self.upload(True):
            return False
        if accepted and isinstance(metrics.get('eval'), dict):
            self._publish(version)
        return True

    def _publish(self, version):
        """Register a gate-approved global model, SF-12. Failure is logged, not fatal.

        The version waits in the registry until the coordinator signs it off.
        Its parent is the newest registered version whatever its status, since
        training continued from it.
        """
        try:
            parent = transfer.latest_model(self.bucket_hz(), status='any')
            entry = transfer.publish_model(
                self.run_id, self.cur_seq, self._round(), self.bucket_hz(), version,
                parent=parent['version'] if parent else None, eval_report=self._eval_report)
            self.logger.info('Published model {} for {} Hz, parent {}, pending sign-off'.format(
                entry['version'], self.bucket_hz(), entry.get('parent')))
        except transfer.TransferFailed as e:
            self.logger.error(
                'Could not publish the approved model to the registry: {}'.format(e))
