# Underworld3 Benchmarks

Geodynamics benchmarks for comparing Underworld3 models with analytical solutions, published results, and other solvers.

## Getting Started

1. [Install Underworld3 v3.2.0](docs/advanced/running-benchmarks.md#install-underworld3).
2. [Run and test the Darcy flow demo](demo/README.md).
3. [Browse the benchmark catalog](docs/benchmark_catalog.md) for other cases and their reference results.

## Test Results

| Underworld3 branch | Pytest |
| --- | --- |
| [Stable branch](https://github.com/underworldcode/underworld3/tree/main) | [Stable results](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite.yml) |
| [Development branch](https://github.com/underworldcode/underworld3/tree/development) | [Development results](https://github.com/gthyagi/UW3-benchmarks/actions/workflows/benchmark-suite-development.yml) |

Stable tests use Underworld3 v3.2.0.

## Contribute a new benchmark

Follow the [contribution guide](CONTRIBUTING.md) to fork the repository, adapt the demo, and submit your case. See the [developer guides](docs/developer/index.md) for testing and plotting conventions.
