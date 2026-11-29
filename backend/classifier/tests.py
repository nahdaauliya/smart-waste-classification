import io
import tempfile

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from PIL import Image


class ClassifyViewTests(TestCase):
    """Regression tests for the shared upload/camera classification flow."""

    def setUp(self):
        temp_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(override_settings(MEDIA_ROOT=temp_dir))

    @staticmethod
    def make_image_file(name, image_format="PNG", size=(16, 16)):
        buffer = io.BytesIO()
        Image.new("RGB", size, color=(90, 150, 80)).save(
            buffer, format=image_format
        )

        content_type = (
            "image/png" if image_format == "PNG" else "image/jpeg"
        )

        return SimpleUploadedFile(
            name,
            buffer.getvalue(),
            content_type=content_type,
        )

    def post_image(self, uploaded_file):
        return self.client.post("/classify/", {"image": uploaded_file})

    def test_gallery_upload_uses_existing_pipeline(self):
        response = self.post_image(self.make_image_file("plastic.png"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Image uploaded successfully!")
        self.assertTrue(
            response.context["image_url"].startswith(
                "/media/waste_images/"
            )
        )

    def test_camera_captured_file_is_accepted_by_same_endpoint(self):
        uploaded = self.make_image_file(
            "ecosort-photo-1700000000000.jpg",
            image_format="JPEG",
        )

        response = self.post_image(uploaded)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Image uploaded successfully!")
        self.assertIn(
            "ecosort-photo-",
            response.context["image_url"],
        )

    def test_captured_photo_preview_is_rendered_after_post(self):
        uploaded = self.make_image_file(
            "ecosort-photo-preview.jpg",
            image_format="JPEG",
        )

        response = self.post_image(uploaded)
        image_url = response.context["image_url"]

        self.assertContains(response, f'src="{image_url}"')
        self.assertContains(response, "Image ready for analysis")

    def test_non_image_file_is_rejected(self):
        uploaded = SimpleUploadedFile(
            "notes.txt",
            b"this is not an image",
            content_type="text/plain",
        )

        response = self.post_image(uploaded)

        self.assertContains(response, "not a valid image")
        self.assertNotIn("image_url", response.context)

    def test_file_larger_than_5mb_is_rejected(self):
        buffer = io.BytesIO()
        Image.new("RGB", (1400, 1400), color=(30, 30, 30)).save(
            buffer, format="BMP"
        )

        uploaded = SimpleUploadedFile(
            "huge.bmp",
            buffer.getvalue(),
            content_type="image/bmp",
        )

        self.assertGreater(uploaded.size, 5 * 1024 * 1024)

        response = self.post_image(uploaded)

        self.assertContains(response, "must not exceed 5 MB")
        self.assertNotIn("image_url", response.context)

    def test_missing_image_is_rejected(self):
        response = self.client.post("/classify/", {})

        self.assertContains(response, "Please upload an image first.")

    def test_page_offers_both_sources_without_starting_camera(self):
        response = self.client.get("/classify/")

        self.assertContains(response, "Upload Image")
        self.assertContains(response, "Take Photo")
        self.assertContains(response, 'id="image"')
        self.assertContains(response, 'name="image"')
        self.assertContains(response, "Capture Photo")
        self.assertContains(response, "Retake Photo")
        self.assertContains(response, "Cancel Camera")
