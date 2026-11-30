# Privacy

This distribution excludes historical invoice datasets, per-invoice benchmark outputs, custom trained weights and original Git history. No private model exception is permitted. Synthetic demo data is generated locally and does not represent fiscal documents. Runtime images, access keys and results may be sensitive; do not commit them or share logs without authorization.

QR and Tesseract are local by default. Optional QReader/PaddleOCR may download public model dependencies. PaddleOCR uses private temporary directories, cleaned on normal Python return or exception; abrupt termination can leave files, so use a private TMPDIR for real data. Dependency logs and caching require review. Cloud vision is disabled by default and must be explicitly enabled with authorization; images may then leave your environment. No formal privacy or compliance certification is claimed.

Review all uncertain candidates; valid structure, checksum and agreement do not verify fiscal authenticity.
