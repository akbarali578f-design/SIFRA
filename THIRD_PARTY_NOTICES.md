# Third-Party Components

The project is branded SIFRA. That does not change the origin or licensing of
components incorporated into the server framework.

- Neural Honeytrace / NeurHT: https://github.com/NeurHT/NeurHT
  The source framework, HoneyTunnel wrappers and upstream reproduction scripts
  are retained with provenance. A redistribution license was not present in
  the supplied snapshot and was not located on the repository landing page
  checked on 2026-12-07. Obtain and verify the applicable permission before
  public redistribution of these portions.
- ModelGuard: https://github.com/Yoruko-Tang/ModelGuard
  The upstream README identifies ModelGuard as its source framework. The
  repository advertises an MIT license; verify the applicable version and
  restore its complete notice for all covered files before distribution.
- pretrained-models.pytorch: https://github.com/Cadene/pretrained-models.pytorch
  The vendored `pretrainedmodels` import name is preserved. The upstream
  project provides a BSD 3-Clause license, whose full notice must be restored
  and matched to this vendored snapshot before distribution.
- Torchvision and copied architecture implementations: preserve all original
  source comments, author notices and source links. Per-file permissions may
  differ from the framework license.

DAWN, EWE, MEA-Defender and other baseline labels describe actual comparison
methods. Renaming them to SIFRA would misstate the experimental conditions.

Renamed imports and relocated paths do not confer new ownership. No copyright
notice or source URL was intentionally removed during namespace relocation.
