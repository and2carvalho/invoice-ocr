"""Integration tests for API endpoints."""

from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_returns_ok(self, client: TestClient) -> None:
        """Test that health endpoint returns 200."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "ocr_engine" in data
        assert "uptime_seconds" in data

    def test_health_response_structure(self, client: TestClient) -> None:
        """Test health response has all required fields."""
        response = client.get("/health")
        data = response.json()

        required_fields = [
            "status",
            "version",
            "ocr_engine",
            "ocr_engine_available",
            "uptime_seconds",
        ]

        for field in required_fields:
            assert field in data, f"Missing field: {field}"


class TestValidateEndpoint:
    """Tests for the /validate endpoint."""

    def test_validate_valid_key(
        self, client: TestClient, valid_access_key: str
    ) -> None:
        """Test validation of a valid access key."""
        response = client.post(
            "/validate",
            json={"access_key": valid_access_key},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_valid"] is True
        assert data["validation"]["format_valid"] is True
        assert data["validation"]["checksum_valid"] is True

    def test_validate_invalid_key(self, client: TestClient) -> None:
        """Test validation of an invalid access key."""
        # Key with wrong check digit
        from src.extraction.validator import calculate_check_digit
        base = ("35" + "2503" + "0" * 13 + "1" + "55" + "001" + "000000123" + "1" + "23456789")
        invalid_key = base + str((calculate_check_digit(base) + 1) % 10)

        response = client.post(
            "/validate",
            json={"access_key": invalid_key},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["is_valid"] is False
        assert data["validation"]["checksum_valid"] is False

    def test_validate_short_key(self, client: TestClient) -> None:
        """Test validation of key with wrong length."""
        response = client.post(
            "/validate",
            json={"access_key": "12345"},
        )

        # Should return 422 (validation error) due to min_length constraint
        assert response.status_code == 422

    def test_validate_extracts_components(
        self, client: TestClient, valid_access_key: str
    ) -> None:
        """Test that validation extracts key components."""
        response = client.post(
            "/validate",
            json={"access_key": valid_access_key},
        )

        data = response.json()
        validation = data["validation"]

        assert validation["uf_code"] == "35"
        assert validation["uf_name"] == "SP"
        assert validation["model"] == "55"
        assert validation["model_name"] == "NF-e"


class TestProcessEndpoint:
    """Tests for the /process endpoint."""

    def test_process_requires_image(self, client: TestClient) -> None:
        """Test that process endpoint requires image field."""
        response = client.post("/process", json={})

        assert response.status_code == 422  # Validation error

    def test_process_with_simple_image(
        self, client: TestClient, sample_image_base64: str
    ) -> None:
        """Test processing a simple image (may not find key)."""
        response = client.post(
            "/process",
            json={
                "image": sample_image_base64,
                "options": {
                    "timeout_seconds": 30,
                    "preprocessing": {
                        "auto_rotate": True,
                        "enhance_contrast": True,
                        "denoise": True,
                    },
                },
            },
        )

        assert response.status_code == 200
        data = response.json()

        # Should have required response structure
        assert "success" in data
        assert isinstance(data["success"], bool)

        if not data["success"]:
            assert "error" in data
            assert "code" in data["error"]
            assert "message" in data["error"]

    def test_process_response_structure_on_error(
        self, client: TestClient, sample_image_base64: str
    ) -> None:
        """Test that error response has proper structure."""
        response = client.post(
            "/process",
            json={"image": sample_image_base64},
        )

        data = response.json()

        if not data["success"]:
            error = data["error"]
            assert "code" in error
            assert "message" in error

            if "details" in error and error["details"]:
                details = error["details"]
                assert "suggestions" in details
                assert isinstance(details["suggestions"], list)

    def test_process_with_default_options(
        self, client: TestClient, sample_image_base64: str
    ) -> None:
        """Test processing with default options."""
        response = client.post(
            "/process",
            json={"image": sample_image_base64},
        )

        assert response.status_code == 200

    def test_process_invalid_base64(self, client: TestClient) -> None:
        """Test processing with invalid base64."""
        response = client.post(
            "/process",
            json={"image": "not-valid-base64!!!"},
        )

        assert response.status_code == 400  # Bad request

    def test_process_with_data_url_prefix(
        self, client: TestClient, sample_image_base64: str
    ) -> None:
        """Test processing image with data URL prefix."""
        data_url = f"data:image/png;base64,{sample_image_base64}"

        response = client.post(
            "/process",
            json={"image": data_url},
        )

        assert response.status_code == 200


class TestAPIErrors:
    """Tests for API error handling."""

    def test_404_for_unknown_endpoint(self, client: TestClient) -> None:
        """Test that unknown endpoints return 404."""
        response = client.get("/unknown/endpoint")
        assert response.status_code == 404

    def test_method_not_allowed(self, client: TestClient) -> None:
        """Test that wrong methods return 405."""
        # /health only allows GET
        response = client.post("/health")
        assert response.status_code == 405

    def test_invalid_json(self, client: TestClient) -> None:
        """Test handling of invalid JSON."""
        response = client.post(
            "/process",
            content="not json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422
