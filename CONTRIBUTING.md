## Contributing

The best way to contribute to the MLCommons is to get involved with one of our many project communities. You find more information about getting involved with MLCommons [here](https://mlcommons.org/en/get-involved/#getting-started). 

Generally we encourage people to become a MLCommons member if they wish to contribute to MLCommons projects, but outside pull requests are very welcome too.

Regardless of if you are a member, your organization needs to sign the MLCommons CLA. Please fill out this [CLA sign up form](https://forms.gle/Ew1KkBVpyeJDuRw67) form to get started.

MLCommons project work is tracked with issue trackers and pull requests. Modify the project in your own fork and issue a pull request once you want other developers to take a look at what you have done and discuss the proposed changes. Ensure that cla-bot and other checks pass for your Pull requests.

To set up a development environment and run the checks, see the [development guide](doc/DEVELOPMENT.md). Run `just gate` before you open a pull request.

### Releases

Each merge to `main` that changes the package (`src/`, `schema/`, `pyproject.toml`, `setup.py`, `README.md`, `LICENSE.md` or `MANIFEST.in`) is published to PyPI once the required checks pass. The release workflow raises the patch number unless a maintainer labels the pull request before merging it:

- `minor`: new behaviour that keeps working code working. Releases `X.(Y+1).0`.
- `major`: a change that breaks existing users. Releases `(X+1).0.0`.

These labels change the version, so leave a small change unlabelled. The release notes group pull requests by label (see `.github/release.yml`).
