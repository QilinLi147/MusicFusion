# MusicFusion

Official code for *MusicFusion: Multi-Level Coordination for Multi-View Music Emotion Recognition*. The revision evaluates binary arousal and valence on held-out dynamic annotation intervals. Its fixed content-group split is shared by every model seed and P/R/T configuration.

## Install

Use Python 3.10 or newer. Install a CUDA build of PyTorch for GPU training, then run:

```bash
python -m pip install -r requirements.txt
python tests/test_redesign_modules.py
python tests/test_mechanism_controls.py
```

## Data and exact splits

Supply the original, lawfully obtained paired feature arrays and native continuous labels. The expected layout is defined in `lib/config.py`. At the data root, Memo uses `memo/`, PMEmo uses `data_PMEmo/`, 1000songs uses `data_1000songs/` and DEAM uses `DEAM/processed/`. The two feature files in each directory are `mel_spec.npy` and `cochlegram.npy`. Label files are `label_a.npy` and `label_v.npy`, under `labels/` for Memo and DEAM. Data and trained weights are supplied separately from this repository.

```bash
python prepare_manifests.py --data-root /path/to/dataset --output manifests
```

This reads the published song-to-row and exact-content ownership records, verifies the SHA-256 of all 16 source arrays, and reconstructs the original four training manifests byte for byte. Each manifest identifies the input row, song, content group, start/end, native rating and partition. The versioned metadata excludes individual labels and audio. Dataset-specific audit JSON records give the expected hashes, partition counts and exact-overlap checks. The training CLI requires the verified manifest. Grouping uses exact song-feature identity and, where available on Memo, audio identity. Perceptual near-duplicates have not been exhaustively evaluated.

| Corpus | Song IDs | Inputs | Interval / hop (seconds) | Train / validation / test groups |
| --- | ---: | ---: | ---: | --- |
| Memo2496 | 2,002 | 92,092 | 1 / 1 | 1,163 / 388 / 388 |
| 1000songs | 744 | 45,384 | 0.5 / 0.5 | 446 / 149 / 149 |
| PMEmo | 767 | 36,434 | 0.5 / 0.5 | 455 / 152 / 152 |
| DEAM | 1,802 | 64,983 | 1 / 1 | 1,081 / 360 / 361 |

The binary positive class exceeds 0.5 on PMEmo and zero on the other three native scales. A tie is negative. MusicFusion fits no external scaler to stored features. Its training-time BatchNorm statistics are used in evaluation mode. All five model seeds share partition seed 1137.

## Single run

```bash
python train_musicfusion.py --dataset pmemo --label-mode a \
  --data-root /path/to/dataset --manifest manifests/pmemo.csv \
  --modules 111 --seed 42 --workers 0 --run-dir runs/pmemo_full
```

The switch bits are ProtoAlign, ReliaPseudo and TriDistill in order. `000` gives the same supervised backbone with all three disabled. `111` enables all three. The revision CLI defaults to batch 1,024, AdamW, learning rate 0.002, weight decay 0.0001, 40 epochs and loss weights 0.01 / 0.50 / 0.05. Each epoch is assessed on validation macro-F1; the earliest best checkpoint is reloaded for a single held-out test export. The five training seeds are 42, 2026, 2027, 2028 and 2029. The trained systems used Linux, PyTorch 2.9.1 and FP32 with CUDA TF32 enabled. CPU or other versions can produce small probability differences.

For the primary ReliaPseudo objective the CLI explicitly passes `--relia-target-mode agreement_consistency`. The first fusion pass supplies a detached distribution and must agree with the stored pseudo class; the second pass receives the consistency gradient. Use `--relia-target-mode soft` for the separate historical mixture control. A direct call to the low-level library constructor retains its earlier soft default for compatibility; pass the mode explicitly when using that class outside the training entry point. The earlier public release is commit `382a874`; its defaults do not establish which settings produced old submission tables.

A completed run includes config, history, selected checkpoint, test probabilities and row identifiers, test metrics and prediction/checkpoint hashes. `--resume` continues from the last compatible checkpoint or validates a completed run. `--pilot` allows a shortened budget without exporting test predictions. Use a separate run directory for each configuration.

## Factorial runs and independent scoring

```bash
python run_factorial.py --data-root /path/to/dataset --manifests manifests --output runs
python run_factorial.py --dataset pmemo --label-mode a --seed 42 \
  --data-root /path/to/dataset --manifests manifests --output runs --execute
python verify_factorial.py --runs runs --manifests manifests --output factorial.csv
```

The first command lists all 320 unique configurations. The second executes the eight switches for one task and seed; omit the three filters to execute the full grid. Re-scoring requires the complete grid. It checks held-out row identity, labels, selected epochs, hashes and independently calculated metrics before writing the 64 cells with five seed values, means and sample SDs. An interval contains one annotation and one prediction; these are dynamic-unit scores.

## Acoustic front end

For a licensed Memo audio file and a row's native start time, this reproduces the tested one-second Mel extraction:

```bash
python -m pip install "librosa==0.11.0" soundfile
python memo_mel.py --audio path/to/song.mp3 --start 14.0 --output memo_mel.npy
```

This path averages channels at the native sample rate, uses FFT 2,048 and hop 512, and retains 128 bands and up to the 87 stored columns. Use the audio recording version corresponding to the feature archive. The original audit spot-checked three windows per available Memo song. We have no equivalent raw-audio verification for all other corpora or for the cochleagram extractor, so the reproducible training input for those routes is the checksum-verified archive.


## Memo2496 citation

If you use Memo2496, please cite:

> Q. Li, C. L. P. Chen, and T. Zhang, “Memo2496: Expert-Annotated Dataset and
> Dual-View Adaptive Framework for Music Emotion Recognition,” *IEEE
> Transactions on Affective Computing*, vol. 17, no. 4, pp. 4684–4697, 2026.
> [DOI 10.1109/TAFFC.2026.3715195](https://doi.org/10.1109/TAFFC.2026.3715195).

```bibtex
@ARTICLE{11614753,
  author={Li, Qilin and Chen, C. L. Philip and Zhang, Tong},
  journal={IEEE Transactions on Affective Computing},
  title={Memo2496: Expert-Annotated Dataset and Dual-View Adaptive Framework for Music Emotion Recognition},
  year={2026},
  volume={17},
  number={4},
  pages={4684-4697},
  keywords={Labeling;Music;Multiple signal classification;Modeling;Emotion recognition;Annotations;Convolutional neural networks;Tracking;Protocols;Conferences;Music emotion recognition;affective computing;dual-view learning;cross-attention fusion;pseudo-label learning;contrastive memory;expert-annotated dataset;instrumental music dataset},
  doi={10.1109/TAFFC.2026.3715195}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
