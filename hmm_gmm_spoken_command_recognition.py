"""
HMM-GMM isolated spoken-command recognition.

Dataset: Google Speech Commands Dataset v0.01 (five command classes).
This script is intentionally implemented with NumPy, SciPy, scikit-learn,
and matplotlib so that every major processing step can be inspected.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import spectrogram
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "speech_commands"
OUTPUT_DIR = ROOT / "outputs"
COMMANDS = ["yes", "no", "up", "down", "left"]

# 13 MFCC coefficients plus delta and double-delta features are used.
N_MFCC = 13
HMM_STATES = 5
GMM_COMPONENTS = 2
TRAIN_ITERATIONS = 8
RANDOM_SEED = 42


def hz_to_mel(hz):
    """Convert frequency in Hz to the Mel scale."""
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    """Convert frequency on the Mel scale back to Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 700.0)


def make_mel_filterbank(sample_rate, n_fft=512, n_filters=40):
    """Create an approximately triangular Mel filter bank."""
    mel_points = np.linspace(hz_to_mel(0), hz_to_mel(sample_rate / 2), n_filters + 2)
    hz_points = mel_to_hz(mel_points)
    fft_bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    fft_bins = np.clip(fft_bins, 0, n_fft // 2)

    filters = np.zeros((n_filters, n_fft // 2 + 1))
    for m in range(1, n_filters + 1):
        left, center, right = fft_bins[m - 1:m + 2]
        if left == center:
            center += 1
        if center == right:
            right += 1
        center = min(center, n_fft // 2)
        for k in range(left, center):
            filters[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            filters[m - 1, k] = (right - k) / max(right - center, 1)
    return filters


def frame_signal(signal, frame_length=400, frame_step=160):
    """Split a signal into overlapping frames."""
    if len(signal) < frame_length:
        pad = frame_length - len(signal)
        signal = np.pad(signal, (0, pad), mode="constant")
    n_frames = 1 + (len(signal) - frame_length) // frame_step
    indices = np.arange(n_frames)[:, None] * frame_step + np.arange(frame_length)
    return signal[indices]


def compute_delta(features, width=2):
    """Compute regression delta features."""
    padded = np.pad(features, ((width, width), (0, 0)), mode="edge")
    denominator = 2.0 * sum(n * n for n in range(1, width + 1))
    delta = np.zeros_like(features)
    for n in range(1, width + 1):
        delta += n * (padded[width + n:width + n + len(features)]
                      - padded[width - n:width - n + len(features)])
    return delta / denominator


def extract_mfcc(wave, sample_rate):
    """Perform pre-emphasis, framing, FFT, Mel filtering and DCT."""
    wave = wave.astype(np.float64)
    wave = wave - np.mean(wave)
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave /= peak

    emphasized = np.append(wave[0], wave[1:] - 0.97 * wave[:-1])
    frames = frame_signal(emphasized)
    window = np.hamming(frames.shape[1])
    frames *= window

    n_fft = 512
    spectrum = np.abs(np.fft.rfft(frames, n=n_fft))
    power = spectrum ** 2 / n_fft
    mel_filters = make_mel_filterbank(sample_rate, n_fft=n_fft)
    mel_energy = np.maximum(power @ mel_filters.T, np.finfo(float).eps)
    log_mel = np.log(mel_energy)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    delta = compute_delta(mfcc)
    delta2 = compute_delta(delta)
    # Keep coefficients in their native scale; GMM regularization handles
    # covariance conditioning. Frame-wise standardization would remove the
    # command-dependent cepstral profile.
    return np.hstack([mfcc, delta, delta2]).astype(np.float64)


def read_wav(path):
    """Read mono PCM speech and normalize it for analysis."""
    sample_rate, wave = wavfile.read(path)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if np.issubdtype(wave.dtype, np.integer):
        wave = wave.astype(np.float64) / max(np.max(np.abs(wave)), 1)
    else:
        wave = wave.astype(np.float64)
    return sample_rate, wave


def estimate_pitch_autocorrelation(signal, sample_rate, frame_ms=30):
    """Estimate an interpretable pitch value with autocorrelation."""
    frame_len = int(frame_ms * sample_rate / 1000)
    frame = signal[len(signal)//2 - frame_len//2:
                   len(signal)//2 + frame_len//2]
    if len(frame) < frame_len:
        frame = np.pad(frame, (0, frame_len - len(frame)))
    frame = frame - np.mean(frame)
    corr = np.correlate(frame, frame, mode="full")[len(frame)-1:]
    min_lag = int(sample_rate / 400)
    max_lag = int(sample_rate / 70)
    max_lag = min(max_lag, len(corr)-1)
    if max_lag <= min_lag:
        return 0.0
    peak_lag = min_lag + np.argmax(corr[min_lag:max_lag + 1])
    return sample_rate / peak_lag if corr[peak_lag] > 0.3 * corr[0] else 0.0


def calculate_zcr(signal):
    """Calculate the fraction of sign changes in a waveform."""
    if len(signal) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(np.sign(signal))) / 2.0))


class LeftRightHmmGmm:
    """A five-state left-to-right HMM whose emissions are GMMs."""

    def __init__(self, command, n_states=HMM_STATES,
                 n_components=GMM_COMPONENTS, seed=RANDOM_SEED):
        self.command = command
        self.n_states = n_states
        self.n_components = n_components
        self.seed = seed
        self.initial = np.zeros(n_states)
        self.initial[0] = 1.0
        self.transition = np.zeros((n_states, n_states))
        for i in range(n_states - 1):
            self.transition[i, i] = 0.6
            self.transition[i, i + 1] = 0.4
        self.transition[-1, -1] = 1.0
        self.gmms = []

    def segment_frames(self, sequence):
        """Viterbi-style equal segmentation used for GMM initialization."""
        boundaries = np.linspace(0, len(sequence), self.n_states + 1).round().astype(int)
        groups = []
        for i in range(self.n_states):
            start, end = boundaries[i], max(boundaries[i] + 1, boundaries[i + 1])
            groups.append(sequence[start:end])
        return groups

    def fit(self, sequences, iterations=TRAIN_ITERATIONS):
        """Segmental K-means/Baum-Welch-style HMM-GMM training."""
        if not sequences:
            raise ValueError("No training sequences for " + self.command)

        # Initialize by dividing each observation sequence into equal segments.
        state_frames = [[] for _ in range(self.n_states)]
        for seq in sequences:
            for state, frames in enumerate(self.segment_frames(seq)):
                state_frames[state].append(frames)

        for state in range(self.n_states):
            x = np.vstack(state_frames[state])
            effective_components = min(
                self.n_components,
                max(1, len(np.unique(x, axis=0))),
            )
            gmm = GaussianMixture(
                n_components=effective_components,
                covariance_type="diag",
                reg_covar=1e-3,
                random_state=self.seed + state,
                max_iter=100,
            )
            gmm.fit(x)
            self.gmms.append(gmm)

        # Repeated Viterbi alignment and GMM re-estimation constitute
        # segmental expectation-maximization training.
        for _ in range(iterations):
            state_frames = [[] for _ in range(self.n_states)]
            transition_counts = np.zeros_like(self.transition)

            for seq in sequences:
                _, path = self.viterbi(seq)
                for state in range(self.n_states):
                    state_frames[state].append(seq[path == state])
                for previous, following in zip(path[:-1], path[1:]):
                    transition_counts[previous, following] += 1.0
                for state in range(self.n_states - 1):
                    transition_counts[state, state] += 0.0

            # Maximum-likelihood transition estimate with left-right smoothing.
            for i in range(self.n_states - 1):
                outgoing = transition_counts[i].sum()
                if outgoing > 0:
                    self.transition[i] = 0.0
                    self.transition[i, i] = transition_counts[i, i] / outgoing
                    self.transition[i, i + 1] = transition_counts[i, i + 1] / outgoing
                    if self.transition[i].sum() == 0:
                        self.transition[i, i] = 0.6
                        self.transition[i, i + 1] = 0.4

            for state in range(self.n_states):
                groups = [g for g in state_frames[state] if len(g)]
                if not groups:
                    continue
                x = np.vstack(groups)
                effective_components = min(
                    self.n_components,
                    max(1, len(np.unique(x, axis=0))),
                )
                gmm = GaussianMixture(
                    n_components=effective_components,
                    covariance_type="diag",
                    reg_covar=1e-3,
                    random_state=self.seed + state,
                    max_iter=100,
                )
                gmm.fit(x)
                self.gmms[state] = gmm
        return self

    def emission_log_probability(self, sequence):
        """Calculate log GMM emission probability for every frame/state."""
        return np.vstack([gmm.score_samples(sequence) for gmm in self.gmms]).T

    def forward(self, sequence):
        """Forward algorithm: log probability of all state paths."""
        emission = self.emission_log_probability(sequence)
        alpha = np.full((len(sequence), self.n_states), -np.inf)
        alpha[0] = np.log(np.clip(self.initial, np.finfo(float).tiny, 1.0)) + emission[0]
        log_transition = np.log(np.clip(self.transition, np.finfo(float).tiny, 1.0))
        for t in range(1, len(sequence)):
            for j in range(self.n_states):
                alpha[t, j] = emission[t, j] + logsumexp(
                    alpha[t - 1] + log_transition[:, j]
                )
        log_probability = logsumexp(alpha[-1])
        return alpha, log_probability

    def viterbi(self, sequence):
        """Find the single most likely hidden-state path."""
        emission = self.emission_log_probability(sequence)
        log_transition = np.log(np.clip(self.transition, np.finfo(float).tiny, 1.0))
        log_initial = np.log(np.clip(self.initial, np.finfo(float).tiny, 1.0))

        delta = np.full((len(sequence), self.n_states), -np.inf)
        psi = np.zeros((len(sequence), self.n_states), dtype=int)
        delta[0] = log_initial + emission[0]

        for t in range(1, len(sequence)):
            for j in range(self.n_states):
                scores = delta[t - 1] + log_transition[:, j]
                psi[t, j] = np.argmax(scores)
                delta[t, j] = scores[psi[t, j]] + emission[t, j]

        path = np.zeros(len(sequence), dtype=int)
        path[-1] = np.argmax(delta[-1])
        for t in range(len(sequence)-1, 0, -1):
            path[t-1] = psi[t, path[t]]
        return float(np.max(delta[-1])), path


def speaker_id(path):
    """Speech Commands filenames embed a stable speaker hash."""
    # Format: <speaker_hash>_<utterance_type>_<recording_number>.wav
    return Path(path).stem.split("_", 1)[0]


def collect_best_speakers(command, limit=3):
    """Choose speakers with the most recordings for repeated-sample coverage."""
    counts = {}
    for path in glob.glob(str(DATA_DIR / command / "*.wav")):
        sid = speaker_id(path)
        counts[sid] = counts.get(sid, 0) + 1
    return sorted(counts, key=lambda sid: counts[sid], reverse=True)[:limit]


def build_data_split():
    """Build a speaker-independent split using the three most frequent speakers."""
    train, test = [], []
    for command in COMMANDS:
        paths = glob.glob(str(DATA_DIR / command / "*.wav"))
        if not paths:
            raise FileNotFoundError(
                f"Missing command folder: {DATA_DIR / command}. "
                "Download/extract the Speech Commands dataset first."
            )
        speaker_counts = {}
        for path in paths:
            sid = speaker_id(path)
            speaker_counts[sid] = speaker_counts.get(sid, 0) + 1
        ranked = sorted(speaker_counts, key=lambda sid: speaker_counts[sid], reverse=True)
        speaker_set = set(ranked[:6])

        # An unseen speaker is selected globally for a conservative
        # speaker-independent test split.
        all_sids = set(sid for p in paths for sid in [speaker_id(p)])
        holdout = ranked[0]
        for path in paths:
            item = (command, path, speaker_id(path))
            if speaker_id(path) == holdout:
                test.append(item)
            else:
                train.append(item)

    # Cap the per-speaker-independent test set to keep it balanced.
    balanced_test = []
    for command in COMMANDS:
        examples = [item for item in test if item[0] == command]
        examples = sorted(examples, key=lambda x: x[1])
        balanced_test.extend(examples[:40])

    balanced_train = []
    holdout_ids = set(item[2] for item in test)
    for command in COMMANDS:
        examples = [item for item in train if item[0] == command
                    and item[2] not in holdout_ids]
        examples = sorted(examples, key=lambda x: x[1])
        balanced_train.extend(examples[:250])

    return balanced_train, balanced_test


def plot_signal_examples(train_items):
    """Save waveform, spectrogram, ZCR/energy summary and MFCC plots."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    one_per_command = {}
    for command, path, _ in train_items:
        one_per_command.setdefault(command, path)

    for command, path in one_per_command.items():
        sample_rate, wave = read_wav(path)
        mfcc = extract_mfcc(wave, sample_rate)

        fig, ax = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
        time = np.arange(len(wave)) / sample_rate
        ax[0].plot(time, wave)
        ax[0].set_title(f"Waveform: '{command}'")
        ax[0].set_xlabel("Time (seconds)")
        ax[0].set_ylabel("Normalized amplitude")
        ax[0].grid(True, alpha=0.3)

        frame_count = max(1, len(wave) // 256)
        zcr = np.array([
            calculate_zcr(wave[i:i + 512])
            for i in np.linspace(0, max(0, len(wave)-512), frame_count).astype(int)
        ])
        zcr_times = np.arange(len(zcr)) * (len(wave)/frame_count/sample_rate)
        ax[1].plot(zcr_times, zcr)
        ax[1].set_title("Zero-Crossing Rate")
        ax[1].set_xlabel("Time (seconds)")
        ax[1].set_ylabel("ZCR")
        ax[1].grid(True, alpha=0.3)

        f, t, sxx = spectrogram(wave, sample_rate, nperseg=256, noverlap=128)
        ax[2].pcolormesh(t, f, 10*np.log10(sxx + 1e-12),
                         shading="gouraud", cmap="magma")
        ax[2].set_ylim(0, min(4000, sample_rate/2))
        ax[2].set_title("Spectrogram")
        ax[2].set_xlabel("Time (seconds)")
        ax[2].set_ylabel("Frequency (Hz)")
        fig.savefig(OUTPUT_DIR / f"{command}_waveform_spectrogram_zcr.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        img = ax.imshow(mfcc.T, aspect="auto", origin="lower",
                        extent=[0, len(mfcc)*(160/sample_rate), 0, mfcc.shape[1]],
                        cmap="viridis")
        ax.set_title(f"MFCC + Delta + Delta-Delta: '{command}'")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Feature index")
        fig.colorbar(img, ax=ax, label="Coefficient value")
        fig.savefig(OUTPUT_DIR / f"{command}_mfcc.png", dpi=200)
        plt.close(fig)


def evaluate():
    """Train and evaluate all command-specific HMM-GMM models."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_items, test_items = build_data_split()
    if not test_items:
        raise RuntimeError("No test recordings were selected.")

    print(f"Training examples: {len(train_items)}")
    print(f"Test examples: {len(test_items)}")
    plot_signal_examples(train_items)

    sequences = {command: [] for command in COMMANDS}
    for command, path, sid in train_items:
        sample_rate, wave = read_wav(path)
        features = extract_mfcc(wave, sample_rate)
        sequences[command].append(features)

    # Learn one global feature transform from training data only. This prevents
    # utterance scale and MFCC coefficient magnitude from dominating GMM scores.
    scaler = StandardScaler()
    training_frames = np.vstack([sequence for values in sequences.values()
                                 for sequence in values])
    scaler.fit(training_frames)
    sequences = {
        command: [scaler.transform(sequence) for sequence in values]
        for command, values in sequences.items()
    }

    models = {}
    for command in COMMANDS:
        print(f"Training HMM-GMM: {command}")
        models[command] = LeftRightHmmGmm(command).fit(sequences[command])

    references = []
    hypotheses = []
    details = []
    for command, path, sid in test_items:
        sample_rate, wave = read_wav(path)
        features = extract_mfcc(wave, sample_rate)
        features = scaler.transform(features)

        scores = {}
        paths = {}
        for candidate, model in models.items():
            _, log_probability = model.forward(features)
            viterbi_score, state_path = model.viterbi(features)
            # Normalize path probability by utterance length because recordings
            # contain slightly different numbers of frames.
            scores[candidate] = log_probability / len(features)
            paths[candidate] = (viterbi_score, state_path)

        predicted = max(scores, key=scores.get)
        references.append(command)
        hypotheses.append(predicted)
        details.append({
            "reference": command,
            "predicted": predicted,
            "correct": command == predicted,
            "speaker": sid,
            "file": Path(path).name,
            "scores": scores,
            "viterbi": predicted,
        })

    accuracy = np.mean(np.array(references) == np.array(hypotheses))
    substitutions = sum(r != h for r, h in zip(references, hypotheses))
    # Isolated-word recognition has one reference and one hypothesis per sample.
    # There are therefore no insertions or deletions in this experiment.
    wer = substitutions / len(references)
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"WER: {wer:.4f}")

    cm = confusion_matrix(references, hypotheses, labels=COMMANDS)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(COMMANDS)), labels=COMMANDS)
    ax.set_yticks(np.arange(len(COMMANDS)), labels=COMMANDS)
    ax.set_xlabel("Predicted command")
    ax.set_ylabel("Reference command")
    ax.set_title(f"Confusion Matrix (Accuracy={accuracy*100:.2f}%)")
    for i in range(len(COMMANDS)):
        for j in range(len(COMMANDS)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    with open(OUTPUT_DIR / "recognition_results.csv", "w", encoding="utf-8") as f:
        f.write("Recording,Reference,Predicted,Result,Speaker\n")
        for item in details:
            f.write(f"{item['file']},{item['reference']},{item['predicted']},"
                    f"{'Correct' if item['correct'] else 'Wrong'},{item['speaker']}\n")

    with open(OUTPUT_DIR / "metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"Training examples: {len(train_items)}\n")
        f.write(f"Test examples: {len(test_items)}\n")
        f.write(f"Accuracy: {accuracy:.6f}\n")
        f.write(f"Accuracy percent: {accuracy*100:.2f}%\n")
        f.write(f"WER: {wer:.6f}\n")
        f.write("Substitutions: {0}\n".format(substitutions))
        f.write("Deletions: 0\n")
        f.write("Insertions: 0\n")

    return train_items, test_items, models, accuracy, wer, details


if __name__ == "__main__":
    evaluate()
