# Third-party code

The OpenFold patch applies to commit `4b41059694619831a7db195b7e0988fc4ff3a307` of https://github.com/aqlaboratory/openfold. Its modified source files retain their Apache-2.0 copyright and license headers; the complete upstream LICENSE remains in the fetched source. The native attention helper is distributed under the same Apache-2.0 terms. The patch changes extension build/import behavior and backend dispatch, not model parameter names or architecture.

ESMFold/fair-esm is installed from the upstream MIT-licensed package. Existing model code attribution remains in the README and source. No model weights are redistributed inside the container.
