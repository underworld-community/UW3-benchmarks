#!/usr/bin/env bash
# Build and run the sinking-block plugin shipped with an ASPECT installation.
set -euo pipefail

aspect_root=${Aspect_DIR:-/home/dealii/aspect}
aspect_config="$aspect_root/lib/cmake/Aspect"
case_source="$aspect_root/benchmarks/sinking_block"
reference=-3.9653490659799203e-10
tolerance=0.01

echo "ASPECT source commit: $(git -C "$aspect_root" rev-parse HEAD)"
aspect-release --version

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cp "$case_source/CMakeLists.txt" "$case_source/sinking_block.cc" "$case_source/blank.prm" "$scratch"
cd "$scratch"
cmake -S . -B build -D "Aspect_DIR=$aspect_config"
cmake --build build --parallel 2
cd build

status=0
echo "ASPECT_RESULT,resolution,center_velocity_m_s,fourier_velocity_m_s,relative_error"
for refinement in 5 6; do
    resolution=$((2**refinement))
    cp ../blank.prm input.prm
    cat >> input.prm <<EOF
set Use years in output instead of seconds = false
set Output directory = output-$resolution

subsection Mesh refinement
  set Initial global refinement = $refinement
  set Initial adaptive refinement = 0
end

subsection Material model
  set Model name = SinkingBlockMaterial
  subsection SinkingBlock
    set eta1 = 1e21
    set eta2 = 1e21
    set rho1 = 3200
    set rho2 = 3232
    set method = 0
  end
end
EOF

    aspect-release input.prm
    cat "output-$resolution/point_values.txt"
    if ! awk -v resolution="$resolution" -v reference="$reference" -v tolerance="$tolerance" '
        $1 == 0 && $2 == 256000 && $3 == 384000 &&
        $5 ~ /^-?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$/ {
            count++
            velocity = $5 + 0
            relative = velocity / reference - 1
            if (relative < 0) relative = -relative
            printf "ASPECT_RESULT,%d,%.12g,%.12g,%.8g\n", resolution, velocity, reference, relative
        }
        END {
            if (count != 1) {
                print "Expected one time-zero sample at the block center." > "/dev/stderr"
                exit 1
            }
            if (velocity >= 0 || relative > tolerance) {
                printf "Expected downward velocity within %.1f%% of the Fourier reference.\n", 100 * tolerance > "/dev/stderr"
                exit 1
            }
        }
    ' "output-$resolution/point_values.txt"; then
        status=1
    fi
done
exit "$status"
