# Integration
For local extraction use the CLI, which returns JSON and a nonzero exit code for review/failure. For Python gRPC clients, install the package and run the service:
```python
import grpc
from pathlib import Path
from src.grpc import ocr_pb2, ocr_pb2_grpc

with grpc.insecure_channel("127.0.0.1:50050") as channel:
    stub = ocr_pb2_grpc.OCRServiceStub(channel)
    result = stub.ExtractAccessKey(
        ocr_pb2.ExtractAccessKeyRequest(image=Path("demo.jpg").read_bytes()),
        timeout=90,
    )
    print(result.success, result.requires_review)
```
The inherited Python message classes encode JSON, including the image representation; they are not generated protobuf wire messages. A standard .proto contract and cross-language interoperability must be implemented and tested separately. The HTTP service exposes health and processing endpoints; inspect /docs locally for the current schema. No remote provider is required by default. Do not expose plaintext service ports publicly.
