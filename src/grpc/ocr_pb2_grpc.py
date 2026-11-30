"""Generated gRPC service stubs for OCR service.

This module provides gRPC service definitions compatible with the proto.
"""

import grpc

from . import ocr_pb2


class OCRServiceStub:
    """Client stub for OCRService."""

    def __init__(self, channel: grpc.Channel):
        """Initialize stub with gRPC channel."""
        self.ExtractAccessKey = channel.unary_unary(
            "/ocr.v1.OCRService/ExtractAccessKey",
            request_serializer=ocr_pb2.ExtractAccessKeyRequest.SerializeToString,
            response_deserializer=ocr_pb2.ExtractAccessKeyResponse.FromString,
        )
        self.ValidateAccessKey = channel.unary_unary(
            "/ocr.v1.OCRService/ValidateAccessKey",
            request_serializer=ocr_pb2.ValidateAccessKeyRequest.SerializeToString,
            response_deserializer=ocr_pb2.ValidateAccessKeyResponse.FromString,
        )
        self.HealthCheck = channel.unary_unary(
            "/ocr.v1.OCRService/HealthCheck",
            request_serializer=ocr_pb2.HealthCheckRequest.SerializeToString,
            response_deserializer=ocr_pb2.HealthCheckResponse.FromString,
        )


class OCRServiceServicer:
    """Service interface for OCRService - to be implemented by server."""

    def ExtractAccessKey(
        self,
        request: ocr_pb2.ExtractAccessKeyRequest,
        context: grpc.ServicerContext,
    ) -> ocr_pb2.ExtractAccessKeyResponse:
        """Extract access key from invoice image."""
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented!")
        raise NotImplementedError("Method not implemented!")

    def ValidateAccessKey(
        self,
        request: ocr_pb2.ValidateAccessKeyRequest,
        context: grpc.ServicerContext,
    ) -> ocr_pb2.ValidateAccessKeyResponse:
        """Validate access key."""
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented!")
        raise NotImplementedError("Method not implemented!")

    def HealthCheck(
        self,
        request: ocr_pb2.HealthCheckRequest,
        context: grpc.ServicerContext,
    ) -> ocr_pb2.HealthCheckResponse:
        """Health check."""
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        context.set_details("Method not implemented!")
        raise NotImplementedError("Method not implemented!")


def add_OCRServiceServicer_to_server(servicer: OCRServiceServicer, server: grpc.Server) -> None:
    """Register servicer with gRPC server."""
    rpc_method_handlers = {
        "ExtractAccessKey": grpc.unary_unary_rpc_method_handler(
            servicer.ExtractAccessKey,
            request_deserializer=ocr_pb2.ExtractAccessKeyRequest.FromString,
            response_serializer=lambda x: x.SerializeToString(),
        ),
        "ValidateAccessKey": grpc.unary_unary_rpc_method_handler(
            servicer.ValidateAccessKey,
            request_deserializer=ocr_pb2.ValidateAccessKeyRequest.FromString,
            response_serializer=lambda x: x.SerializeToString(),
        ),
        "HealthCheck": grpc.unary_unary_rpc_method_handler(
            servicer.HealthCheck,
            request_deserializer=ocr_pb2.HealthCheckRequest.FromString,
            response_serializer=lambda x: x.SerializeToString(),
        ),
    }
    generic_handler = grpc.method_handlers_generic_handler(
        "ocr.v1.OCRService",
        rpc_method_handlers,
    )
    server.add_generic_rpc_handlers((generic_handler,))
