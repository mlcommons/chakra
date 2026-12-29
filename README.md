# Chakra

Chakra is an open and interoperable graph-based representation of AI/ML workloads focused on enabling and accelerating AI SW/HW co-design. Chakra execution traces represent key operations, such as compute, memory, and communication, data and control dependencies, timing, and resource constraints.

This is a repository of Chakra schema and a complementary set of tools and capabilities to enable the collection, analysis, generation, and adoption of Chakra execution traces by a broad range of simulators, emulators, and replay tools.

Chakra is under active development as a [MLCommons](https://mlcommons.org/en)® research project. Please see [MLCommons Chakra Working Group](https://mlcommons.org/en/groups/research-chakratracebench/) for more details for participating in this effort.

## Where to start

- **Use Chakra:** read the [User Guide](https://github.com/mlcommons/chakra/blob/main/doc/USER_GUIDE.md).
- **Change Chakra:** read the [Development Guide](https://github.com/mlcommons/chakra/blob/main/doc/DEVELOPMENT.md).

## Install

Chakra needs Python 3.11 or later.

```bash
uv venv chakra_env --python 3.11
source chakra_env/bin/activate
uv pip install mlc-chakra
```

To use `venv` and `pip` instead of [uv](https://docs.astral.sh/uv/), see the [User Guide](https://github.com/mlcommons/chakra/blob/main/doc/USER_GUIDE.md#alternative-install-with-pip).

The [User Guide](https://github.com/mlcommons/chakra/blob/main/doc/USER_GUIDE.md) has a quick start, a troubleshooting section and a description of each tool.

## Tools

- `chakra_linter` grades a finished trace for replay, simulation and analysis. See the [linter guide](src/linter/README.md).
- The [user guide](doc/USER_GUIDE.md) describes the other tools.

## Development

Set up with [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/):

```bash
just setup   # Python 3.11, development tools
just gate    # lint, types, tests and more
```

The [Development Guide](https://github.com/mlcommons/chakra/blob/main/doc/DEVELOPMENT.md) explains the setup, the daily steps, and how to run the CI workflows on your computer.

## Documentation

- [User Guide](https://github.com/mlcommons/chakra/blob/main/doc/USER_GUIDE.md)
- [Development Guide](https://github.com/mlcommons/chakra/blob/main/doc/DEVELOPMENT.md)
- [Chakra Wiki](https://github.com/mlcommons/chakra/wiki)
- [Chakra Traces Library](https://github.com/mlcommons/chakra/wiki/Chakra-Trace-Library)

## Contributing

We actively welcome your pull requests! Please see [`CONTRIBUTING.md`](https://github.com/mlcommons/chakra/blob/main/CONTRIBUTING.md) for more info.

## Citation

A detailed description of the original motivation and guiding principles can be found [here](https://arxiv.org/abs/2605.11333). The paper was published prior to Chakra becoming a MLCommons project. Please cite the following paper when referring to the latest Chakra schema and tools.

```bibtex
@inproceedings{sridharan2026mlcommonschakra,
  title     = {MLCommons Chakra: Advancing Performance Benchmarking and Co-design using Standardized Execution Traces},
  author    = {Sridharan, Srinivas and Balogh, Andy and Beckmann, Bradford M. and Coutinho, Brian and Feng, Louis and Fu, Sheng and Gao, Sanshan and Garakani, Mehryar and Heo, Taekyung and Kanter, David and Ladd, Josh and Li, Ziwei and Liu, Winston and Man, Changhai and Mihailescu, Dan and More, Spandan and Park, Joongun and Ramachandran, Ashwin and Ramakrishnaiah, Vinay and Rashidi, Saeed and Reddi, Vijay Janapa and Sharma, Puneet and Tian, Phio and Won, William and Wu, Hanjiang and Xu, Huan and Yoo, Jinsun and Krishna, Tushar},
  booktitle = {Proceedings of the Ninth Annual Conference on Machine Learning and Systems},
  year      = {2026}
}
```

## License

Chakra is released under the Apache License 2.0. Please see the [`LICENSE.md`](https://github.com/mlcommons/chakra/blob/main/LICENSE.md) file for more information.
