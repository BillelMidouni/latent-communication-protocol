set -eu
mkdir -p outputs
for seed in 901 902 903 904 905
do
 python -m lcp.genesis007 --receiver smollm --kind attention --slots 2 --width 128 --dtype float16 --epochs 6 --seed "$seed" --out "outputs/fit009-$seed" > "outputs/fit009-$seed.log"
done
