#!/usr/bin/env bash
# Run the SGMSE blur trainer on Stanage. Additional arguments go to Hydra.
set -eo pipefail

launcher_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$launcher_dir/../.." && pwd -P)
experiment="$repo_dir/EXPs_SGMSEpls_decoder/blur"

module load Anaconda3/2025.06-1 Ninja/1.11.1-GCCcore-12.2.0 CUDA/12.4.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate grad-tts-masking

export PYTHONPATH="$repo_dir/sgmse${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
export MAX_JOBS="${MAX_JOBS:-2}"

wav_dir=$(cd -- "${LJSPEECH_WAV_DIR:-/mnt/parscratch/users/acp23xt/public/LJSpeech-1.1/wavs}" && pwd -P)
run_root="$launcher_dir/sgmse_runs"
mkdir -p -- "$run_root"
run_dir=$(mktemp -d "$run_root/blur.XXXXXXXX")
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$run_root/.torch_extensions}"

# The sweep reads its inputs two directories above each Hydra job.
filelists="$run_dir/resources/filelists/ljspeech"
mkdir -p -- "$filelists"
ln -s -- "$experiment/checkpts" "$run_dir/checkpts"
ln -s -- "$experiment/resources/cmu_dictionary" "$run_dir/resources/cmu_dictionary"
for split in train valid test; do
    awk -v wav_dir="$wav_dir" '
        sub("^/your_own_repo/LJSpeech-1[.]1/wavs/", "") { $0 = wav_dir "/" $0 }
        { print }
    ' "$experiment/resources/filelists/ljspeech/$split.txt" > "$filelists/$split.txt"
done

printf 'SGMSE run directory: %s\n' "$run_dir"
cd -- "$run_dir"
exec python "$experiment/train.py" -m --config-name=config_swp +data=data_swp model.masking.b=10 "$@"
