# Third-party notices

RRSI is derived from https://github.com/google-research/rrsi at
`be50316e1db05914068a973f322770ef08ed7ba1`, Apache-2.0, copyright Google LLC
and RRSI Authors. All original headers and license copies are retained.

* `third_party/archipelago`: vendored source, Apache-2.0 as verified in its LICENSE.
  No independent package version or upstream revision is recorded in the vendored
  directory; the exact source identity is its Git subtree hash in the license evidence.
* `third_party/harbor_terminus2`: vendored Terminus2 derivative, Apache-2.0,
  with RRSI Authors and Google LLC headers and its own LICENSE. No standalone
  version is declared; the subtree hash identifies the included source.
* Harbor: external coding extra `harbor>=0.27`, not an exact lock and not a claim
  about historical installed versions. PyPI metadata for Harbor 0.27.0 declares
  `Apache-2.0`; its upstream LICENSE also contains Apache License 2.0.
  Evidence: https://pypi.org/pypi/harbor/0.27.0/json and
  https://github.com/laude-institute/harbor/blob/main/LICENSE .
* Runtime package `rrsi` declares version 0.1.0 and Python >=3.10.
  Other optional dependencies remain subject to their own licenses; no dependency
  environment, package cache, Docker image or benchmark dataset is distributed.

The companion research repository's `prototypes/prism_v1_harness/anchors/` and
`tests/fixtures/prism_699dd65/` preserve exact historical RRSI Terminus2 source from
`699dd653b51dca84795d3de34851b1f2f012c5a8`, Apache-2.0, with original headers,
license copies and hash manifests. They are third-party-derived reference code.
