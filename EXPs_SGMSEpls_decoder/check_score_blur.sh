#!/usr/bin/env bash
# Run on the allocated A100 node. Usage: bash check_score_blur.sh [score|blur|both]
# CHECK_SINGLE=1 also runs inference with one checkpoint and reports its actual outcome.
set -eo pipefail

case "${1:-both}" in
    both)  variants=(score blur) ;;
    score) variants=(score) ;;
    blur)  variants=(blur) ;;
    *) printf 'Usage: bash %s [score|blur|both]\n' "$0" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf 'Usage: bash %s [score|blur|both]\n' "$0" >&2
    exit 2
fi

decoder_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(dirname -- "$decoder_dir")
env_dir="$HOME/.conda/envs/grad-tts-masking"
module load Anaconda3/2025.06-1 GCC/12.3.0 CUDA/12.4.0
source activate "$env_dir"
set -u
python_bin="$env_dir/bin/python"

export PYTHONPATH="$repo_dir/sgmse"
export PATH="/opt/apps/el9-znver3/software/staging/Ninja/1.11.1-GCCcore-12.2.0/bin:$PATH"
export CUDA_HOME="$EBROOTCUDA"
export CUDA_PATH="$CUDA_HOME"
export LD_LIBRARY_PATH="$env_dir/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CC=$(command -v gcc)
CXX=$(command -v g++)
export CC CXX
export MAX_JOBS=1 TORCH_CUDA_ARCH_LIST=8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg HYDRA_FULL_ERROR=1

wav_dir=$(cd -- "${LJSPEECH_WAV_DIR:-/mnt/parscratch/users/acp23xt/public/LJSpeech-1.1/wavs}" && pwd -P)
run_parent="${RUN_PARENT:-${TMPDIR:-/tmp}}"
mkdir -p -- "$run_parent"
run_parent=$(cd -- "$run_parent" && pwd -P)
run_dir=$(mktemp -d "$run_parent/sgmse-gradtts.XXXXXXXX")
export TORCH_EXTENSIONS_DIR="$run_dir/extensions"
mkdir -p -- "$TORCH_EXTENSIONS_DIR"
printf 'Python: %s\nOutputs: %s\n' "$python_bin" "$run_dir"

prepare_filelists() {
    "$python_bin" - "$variant_dir/resources/filelists/ljspeech" "$manifests" "$wav_dir" <<'PY'
from itertools import islice
from pathlib import Path
import sys
import wave

source, dest, wav_dir = map(Path, sys.argv[1:])
dest.mkdir(parents=True)
for split, count in (("train", 28), ("valid", 2), ("test", 1)):
    rows = []
    with (source / f"{split}.txt").open() as filelist:
        for line in islice(filelist, count):
            original_path, text = line.rstrip("\n").split("|", 1)
            path = wav_dir / Path(original_path).name
            with wave.open(str(path)) as audio:
                if (audio.getnchannels(), audio.getframerate()) != (1, 22050) or not audio.getnframes():
                    raise ValueError(f"Expected nonempty mono 22050 Hz audio in {path}")
            rows.append(f"{path}|{text}\n")
    if len(rows) != count:
        raise ValueError(f"Expected {count} entries in {split}.txt, found {len(rows)}")
    (dest / f"{split}.txt").write_text("".join(rows))
    if split == "train":
        (dest / "train2.txt").write_text("".join(rows[:2]))
PY
}

run_logged() {
    local logfile=$1
    shift
    "$python_bin" - "$@" <<'PY' 2>&1 | tee "$logfile"
import resource
import shlex
import subprocess
import sys
import time

command = [sys.executable, "-B", *sys.argv[1:]]
print("Command", shlex.join(command), flush=True)
start = time.monotonic()
result = subprocess.run(command)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2
print(f"Exit {result.returncode}, elapsed {time.monotonic() - start:.1f} s, maximum child RSS {rss:.3f} GiB")
sys.exit(result.returncode)
PY
}

train() {
    local stage=$1 filelist=$2 batch=$3 epochs=$4
    run_logged "$out/$stage.log" train.py --config-name=config_swp "${common[@]}" \
        "hydra.run.dir=$out/$stage" "data.train_filelist_path=$manifests/$filelist" \
        "training.pre_checkpoint=$variant_dir/checkpts/grad-tts-new_0.pt" \
        "training.batch_size=$batch" "training.n_epochs=$epochs" \
        training.num_workers=0 training.save_every=1 \
        "training.checkpoint_save=$out/$stage/checkpoint"
}

infer() {
    local stage=$1 checkpoints=$2
    run_logged "$out/$stage.log" inference.py --config-name=config_eval_swp "${common[@]}" \
        "hydra.run.dir=$out/$stage" "data.train_filelist_path=$manifests/train.txt" \
        "eval.code_dir=$variant_dir/" "eval.checkpoint_dir=$checkpoints"
}

verify_outputs() {
    "$python_bin" - "$out" <<'PY'
from array import array
from pathlib import Path
import math
import re
import sys
import wave
import torch

out = Path(sys.argv[1])
for stage, epochs in (("train", 1), ("train30", 30)):
    rows = (out / stage / "tb/train.log").read_text().splitlines()
    if len(rows) != epochs:
        raise ValueError(f"Expected {epochs} epochs in {stage}, found {len(rows)}")
    for row in rows:
        losses = re.findall(r"(?:duration|prior|diffusion) loss = (\S+)", row)
        if len(losses) != 3 or not all(math.isfinite(float(loss)) for loss in losses):
            raise ValueError(f"Invalid training losses in {stage}: {row}")

checkpoints = out / "train30/checkpoint"
first = torch.load(checkpoints / "grad_1.pt", map_location="cpu", weights_only=True)
last = torch.load(checkpoints / "grad_30.pt", map_location="cpu", weights_only=True)
decoder_keys = [k for k, t in last.items() if k.startswith("decoder.") and t.is_floating_point()]
if all(torch.equal(first[k], last[k]) for k in decoder_keys):
    raise ValueError("Decoder weights did not change between epochs 1 and 30")
if not all(t.isfinite().all().item() for t in last.values() if t.is_floating_point()):
    raise ValueError("Nonfinite weights in the final checkpoint")

wav_name = Path((out / "manifests/test.txt").read_text().split("|", 1)[0]).name
converted = out / "infer30/test/converted"
for epoch in range(1, 31):
    path = converted / f"Epoch_{epoch}" / wav_name
    with wave.open(str(path)) as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 22050):
            raise ValueError(f"Unexpected WAV format in {path}")
        samples = array("h", audio.readframes(audio.getnframes()))
        if not samples or min(samples) == max(samples):
            raise ValueError(f"Empty or constant waveform in {path}")
print(f"{out.name} passed. Verified decoder updates and 30 WAVs in {converted}")
PY
}

for variant in "${variants[@]}"; do
    variant_dir="$decoder_dir/$variant"
    out="$run_dir/$variant"
    manifests="$out/manifests"
    prepare_filelists
    cd -- "$variant_dir"

    case "$variant" in
        score) masking=model.masking.a=0.8 ;;
        blur)  masking=model.masking.b=10 ;;
    esac
    common=(+data=data_swp "$masking"
        "data.dev_filelist_path=$manifests/valid.txt" "data.test_filelist_path=$manifests/test.txt"
        "data.cmudict_path=$variant_dir/resources/cmu_dictionary")

    # train.py starts at epoch 1 and uses n_epochs as an exclusive upper bound.
    train train train.txt 28 2
    if [[ ${CHECK_SINGLE:-0} == 1 ]]; then
        if infer infer-one "$out/train/checkpoint"; then
            printf '%s single-checkpoint inference completed.\n' "$variant"
        elif grep -Fq 'IndexError: list index out of range' "$out/infer-one.log" &&
             grep -Fq 'checkpoint_files[i]' "$out/infer-one.log"; then
            printf '%s reproduced the single-checkpoint indexing error. See %s/infer-one.log\n' "$variant" "$out"
        else
            exit 1
        fi
    fi

    # A fresh run from the original encoder checkpoint, one two-example batch per epoch.
    train train30 train2.txt 2 31
    infer infer30 "$out/train30/checkpoint"
    verify_outputs
done
printf 'Finished. Logs, checkpoints, and audio are in %s\n' "$run_dir"
