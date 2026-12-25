# upstream-sync config for GNP50/sculta
UPSTREAM_URL=https://github.com/wrong-nebula/sculta
MIRROR_BRANCH=main
MIRROR_UPSTREAM=main
BRANCHES=(size-and-speed:main mcp-operation-cache:main many-holes-regression:main)
MAX_TRIES=3

test_cmd() {
  # Same suite as upstream's CI.
  cargo test --profile ci \
    -p sculta-core -p sculta-lang -p sculta-cli -p sculta-mcp -p sculta-server -p sculta-print -p sculta-cad \
    -- --skip test_10000_fuzzed_modeling_operations_zero_crashes_zero_nans
}
