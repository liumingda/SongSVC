# SongSVC

**A Modular Pipeline and Multi-Branch Rectified Flow Framework for Mixture-Level Singing Voice Conversion**

Mingda Liu (Bilibili) · Jiatong Shi (Carnegie Mellon University)

[Audio demos](#audio-demos) · [Demo page source](docs/index.html) · [Method](#method) · [Results](#results) · [Usage](#usage) · [Citation](#citation)

SongSVC converts the singer's timbre in a **full song mix** using a target voice reference. It separates the input into vocal and instrumental tracks, converts the vocal with ATR-SVC, and remixes the result with the separated accompaniment. The conversion aims to retain the source lyrics, melody, timing, and dynamics.

## Audio demos

**Same source excerpt, same target reference, four systems.** All clips are converted vocals remixed with accompaniment. Listen for phrasing and lyric clarity, then compare how the vocal sits in the mix.

| ATR-SVC (ours) | SoVITS-SVC | Whisper-vits-SVC | DDSP-SVC |
| --- | --- | --- | --- |
| [Listen](assets/audio3.wav) | [Listen](assets/audio4.wav) | [Listen](assets/audio2.wav) | [Listen](assets/audio1.wav) |

The [standalone listening demo](docs/index.html) includes 30 comparisons (120 clips) from the listening-test archive. Open `docs/index.html` in a browser from a local checkout, or serve the `docs/` directory with GitHub Pages for online playback.

## Method

```mermaid
flowchart LR
    Mix["Source song mix"] --> Sep["Vocal–instrumental separation"]
    Sep -->|Source vocal| SVC["ATR-SVC"]
    Ref["Target voice reference"] --> SVC
    SVC -->|Converted vocal| Remix["Remix"]
    Sep -->|Accompaniment| Remix
    Remix --> Out["Converted song mix"]
```

ATR-SVC uses a shared WaveNet-style rectified-flow decoder to generate vocal mel spectrograms. Each branch starts from a prior built from projected content and volume features plus Gaussian noise. RMVPE provides pitch conditioning, and a pretrained vocoder renders the generated mel spectrograms as waveforms.

| Component | Role |
| --- | --- |
| **Audio Time Reversal (ATR)** | ESPnet-SPK extracts timbre embeddings from the forward and time-reversed reference. During training, each embedding is selected with 50% probability, encouraging the decoder to use timbre cues that survive reversal. |
| **Multi-branch semantic modeling** | Frozen WeNet, Whisper, and ContentVec encoders supply complementary content representations. Each branch has its own content projection and shares pitch, volume, and timbre conditions. |
| **Optimal Candidate Selection (OCS)** | The main comparison ranks conversion candidates by speaker-embedding similarity to the target reference. Generating and scoring multiple candidates adds inference cost. |

### ATR-SVC architecture

![ATR-SVC architecture showing three content encoders plus volume, pitch, and timbre conditioning](docs/assets/figures/atr-svc-architecture.png)

<details>
<summary>Flow-prediction network</summary>

![WaveNet-style flow-prediction network and residual block](docs/assets/figures/flow-prediction-network.png)

</details>

<details>
<summary>Forward vs. reversed timbre embeddings</summary>

![Distribution of cosine similarities between original and reversed recordings, with a mean of 0.8030](docs/assets/figures/timbre-similarity.webp)

</details>

## Evaluation data

![Synthetic song data generation, from structured lyrics to song generation and post-processing](docs/assets/figures/data-generation.png)

**Suno-ATR-Singer** is a synthetic benchmark of **105 songs (approximately 2.7 hours)** after filtering, built around one controlled target-singer identity. It contains aligned vocal, accompaniment, and mixture tracks. The paper describes structured lyric and style prompts, song generation, stem separation, vocal cleanup, and filtering by speaker-embedding similarity.

The benchmark supports controlled comparisons in the same target-singer domain. Performance across unseen singers and commercial recordings remains to be established. Remix quality also depends on the separator, since vocal bleed and instrumental artifacts can carry through to the output.

## Results

Selected metrics from **Table III** of the paper. SIM and PER are measured on the converted vocal. MOS-ts and MOS-n are listener scores on remixed outputs, using 30 samples per system and 15 listeners.

| Method | SIM ↑ | PER ↓ | SingMOS ↑ | SSQA ↑ | MOS-ts ↑ | MOS-n ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ATR-SVC | 0.521 | 26.00 | 3.723 | 3.168 | 2.359 ± 0.005 | **3.989 ± 0.008** |
| SoVITS-SVC | **0.543** | 26.57 | **3.932** | **3.515** | **2.448 ± 0.010** | 3.667 ± 0.054 |
| Whisper-vits-SVC | 0.497 | **23.64** | 3.659 | 3.092 | 1.627 ± 0.003 | 2.454 ± 0.057 |
| DDSP-SVC | 0.434 | 28.12 | 3.640 | 2.986 | 1.867 ± 0.006 | 3.131 ± 0.041 |

**SIM** measures target-singer similarity. **PER** is phoneme error rate. **MOS-ts** rates timbre similarity on a 3-point scale, and **MOS-n** rates naturalness on a 5-point scale.

ATR-SVC achieved the highest listener-rated naturalness among the four systems. SoVITS-SVC led on objective and listener-rated timbre similarity, while Whisper-vits-SVC had the lowest phoneme error rate. In the internal comparison (Table II), the accompaniment-conditioned baseline scored below the modular Base-SVC on all five SongEval metrics.

<details>
<summary>Supplied evaluation tables</summary>

![Supplementary image containing branch-level and system-level evaluation tables](docs/assets/figures/evaluation-tables.webp)

The supplied image lists Whisper-vits-SVC's CL score as 2.448. Table III in the accompanying paper lists 3.448. The results summarized above use the paper.

</details>

## Usage

Clone the repository and install the listed Python dependencies in an environment with compatible PyTorch and torchaudio builds.

```bash
git clone --recurse-submodules https://github.com/liumingda/SongSVC.git
cd SongSVC
python -m pip install -r requirements.txt
```

Before running inference, supply a compatible SVC checkpoint and its configuration, along with the encoder and vocoder assets referenced by that configuration. The full-song pipeline also requires an external music source separation (MSS) checkout, configuration, and checkpoint. Set the local paths in the entry scripts to match your environment.

### Convert a full song mix

```bash
python run_pipeline.py \
  --mss_config /path/to/mss.yaml \
  --mss_ckpt /path/to/mss.pth \
  --input_audio source_mix.wav \
  --svc_model /path/to/svc.pt \
  --target_voice target_reference.wav \
  --svc_key 0 \
  --output_dir results
```

The pipeline writes the final mix to `results/final_complete.wav` and the converted vocal to `results/svc_output.wav`. Use a separate output directory for each run to retain intermediate stems.

### Convert an isolated vocal

```bash
python main.py \
  -i source_vocal.wav \
  -m /path/to/svc.pt \
  -tw target_reference.wav \
  -o converted_vocal.wav \
  -k 0
```

The entry points above illustrate conversion with local checkpoints. The paper's multi-candidate evaluation and scoring are described in Section IV-D of the manuscript.

### Preprocess and train

Set the training and validation audio paths and pretrained asset paths in your SVC configuration.

```bash
python preprocess.py -c /path/to/svc_config.yaml
python train.py -c /path/to/svc_config.yaml
```

The paper reports training ATR-SVC for 200,000 iterations with AdamW and a batch size of 48 on a single RTX 4090. It uses 50 Euler steps for the reported inference experiments.

## Citation

```bibtex
@unpublished{liu_shi_songsvc,
  title  = {{SongSVC}: A Modular Pipeline and Multi-Branch Rectified Flow
            Framework for Mixture-Level Singing Voice Conversion},
  author = {Liu, Mingda and Shi, Jiatong},
  note   = {Manuscript}
}
```

## License

Source code is distributed under the [MIT License](LICENSE).
