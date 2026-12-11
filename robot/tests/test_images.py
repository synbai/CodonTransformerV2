"""Inline image validation tests; fixtures check signatures, not image decoding."""
import base64
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from images import (IMAGE_ONLY_PROMPT, MAX_ATTACHMENTS, MAX_CHAT_BODY_BYTES,
                    MAX_IMAGE_BYTES, MAX_TOTAL_BYTES, attachment_metadata,
                    normalize_attachments)


PNG = b"\x89PNG\r\n\x1a\n"
JPEG = b"\xff\xd8\xff"
WEBP = b"RIFF\x04\x00\x00\x00WEBP"


def image(data=PNG, mime_type="image/png", name="screenshot.png"):
    return {"name": name, "mime_type": mime_type,
            "data_base64": base64.b64encode(data).decode("ascii")}


class ImageValidationTests(unittest.TestCase):
    def test_absent_and_empty_attachments_are_empty(self):
        self.assertEqual(normalize_attachments(), [])
        self.assertEqual(normalize_attachments(None), [])
        self.assertEqual(normalize_attachments([]), [])
        self.assertEqual(attachment_metadata(None), [])

    def test_three_supported_signatures_and_trimmed_names_are_canonical(self):
        original = [image(name="  screenshot.png  "),
                    image(JPEG, "image/jpeg", "photo.jpg"),
                    image(WEBP, "image/webp", "screen.webp")]
        before = copy.deepcopy(original)
        result = normalize_attachments(original)
        self.assertEqual(len(result), MAX_ATTACHMENTS)
        self.assertEqual(result[0]["name"], "screenshot.png")
        self.assertEqual(original, before)
        self.assertIsNot(result, original)
        self.assertIsNot(result[0], original[0])
        self.assertEqual(normalize_attachments(result), result)

    def test_strict_container_fields_and_field_types(self):
        for value in (False, "", {}, (), [None], ["image"], [[image()]],
                      [{"name": "x", "mime_type": "image/png"}],
                      [dict(image(), url="https://example.test/a.png")]):
            with self.subTest(value_type=type(value).__name__), self.assertRaises(ValueError):
                normalize_attachments(value)
        for field in ("name", "mime_type", "data_base64"):
            for value in (None, 42, False, [], {}):
                invalid = image()
                invalid[field] = value
                with self.subTest(field=field, value_type=type(value).__name__), self.assertRaises(ValueError):
                    normalize_attachments([invalid])

    def test_attachment_count_is_bounded(self):
        with self.assertRaisesRegex(ValueError, "at most 3"):
            normalize_attachments([image()] * (MAX_ATTACHMENTS + 1))

    def test_names_are_short_nonempty_and_do_not_contain_paths_or_controls(self):
        self.assertEqual(normalize_attachments([image(name="x" * 200)])[0]["name"], "x" * 200)
        self.assertEqual(normalize_attachments([image(name="تصویر.png")])[0]["name"], "تصویر.png")
        for name in ("", "   ", "x" * 201, "../screen.png", "folder\\screen.png",
                     "screen\n.png", "screen\x00.png", "screen\x7f.png", "screen\x85.png",
                     "screen\u202e.png", "screen\ud800.png"):
            with self.subTest(name_length=len(name)), self.assertRaises(ValueError):
                normalize_attachments([image(name=name)])

    def test_only_exact_supported_mime_types_are_accepted(self):
        for mime_type in ("image/svg+xml", "image/gif", "image/jpg", "image/PNG", "image/png; charset=utf-8", ""):
            with self.subTest(mime_type=mime_type), self.assertRaises(ValueError):
                normalize_attachments([image(mime_type=mime_type)])

    def test_base64_rejects_urls_whitespace_padding_errors_and_non_ascii(self):
        encoded = image()["data_base64"]
        for invalid in ("https://example.test/image.png", "file:///screen.png", "data:image/png;base64," + encoded,
                        encoded + "\n", " " + encoded, encoded[:-1], encoded + "=", "%%%", "é", "\ud800"):
            candidate = image()
            candidate["data_base64"] = invalid
            with self.subTest(length=len(invalid)), self.assertRaises(ValueError):
                normalize_attachments([candidate])

    def test_noncanonical_pad_bits_are_rejected_even_when_decodable(self):
        canonical = image(PNG)["data_base64"]
        # PNG's eight-byte signature needs one padding character. Change only
        # unused pad bits so a permissive decoder produces the same bytes.
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        index = alphabet.index(canonical[-2])
        altered = canonical[:-2] + alphabet[index + 1] + "="
        self.assertEqual(base64.b64decode(altered, validate=True), PNG)
        candidate = image()
        candidate["data_base64"] = altered
        with self.assertRaisesRegex(ValueError, "canonical"):
            normalize_attachments([candidate])

    def test_empty_truncated_and_mismatched_signatures_are_rejected(self):
        for candidate in (image(b""), image(PNG[:-1]), image(JPEG, "image/png"),
                          image(PNG, "image/jpeg"), image(WEBP, "image/jpeg"),
                          image(b"RIFFWEBP", "image/webp"),
                          image(b"RIFF\x04\x00\x00\x00WAVE", "image/webp"),
                          image(b"<svg></svg>")):
            with self.subTest(mime_type=candidate["mime_type"]), self.assertRaises(ValueError):
                normalize_attachments([candidate])

    def test_individual_decoded_limit_accepts_boundary_and_rejects_one_more_byte(self):
        at_limit = image(PNG + b"\x00" * (MAX_IMAGE_BYTES - len(PNG)))
        self.assertEqual(normalize_attachments([at_limit]), [at_limit])
        too_large = image(PNG + b"\x00" * (MAX_IMAGE_BYTES + 1 - len(PNG)))
        with self.assertRaisesRegex(ValueError, "5 MiB"):
            normalize_attachments([too_large])

    def test_combined_decoded_limit_and_chat_body_allowance(self):
        at_limit = image(PNG + b"\x00" * (MAX_IMAGE_BYTES - len(PNG)))
        result = normalize_attachments([at_limit, at_limit])
        self.assertEqual(sum(item["size_bytes"] for item in attachment_metadata(result)), MAX_TOTAL_BYTES)
        body = json.dumps({"message": "x" * 50_000, "attachments": result}).encode("utf-8")
        self.assertLess(len(body), MAX_CHAT_BODY_BYTES)
        with self.assertRaisesRegex(ValueError, "10 MiB"):
            normalize_attachments([at_limit, at_limit, image()])

    def test_metadata_contains_only_names_types_and_decoded_sizes(self):
        attachments = [image(PNG), image(JPEG, "image/jpeg", "photo.jpg"),
                       image(WEBP, "image/webp", "screen.webp")]
        metadata = attachment_metadata(attachments)
        for source, item, size in zip(attachments, metadata, (len(PNG), len(JPEG), len(WEBP))):
            self.assertEqual(item, {"name": source["name"], "mime_type": source["mime_type"], "size_bytes": size})
            self.assertNotIn(source["data_base64"], json.dumps(metadata))
        with self.assertRaises(ValueError):
            attachment_metadata([dict(image(), data_base64="invalid")])

    def test_validation_errors_never_echo_supplied_names_or_image_data(self):
        secret_name = "PRIVATE-ATTACHMENT-NAME"
        secret_data = "SECRET-IMAGE-PAYLOAD"
        for candidate in (image(name=secret_name + "/bad"),
                          dict(image(name=secret_name), data_base64=secret_data),
                          image(secret_data.encode("ascii"), name=secret_name)):
            with self.assertRaises(ValueError) as raised:
                normalize_attachments([candidate])
            self.assertNotIn(secret_name, str(raised.exception))
            self.assertNotIn(secret_data, str(raised.exception))

    def test_image_only_prompt_requests_description_without_starting_design_edits(self):
        self.assertIn("Describe", IMAGE_ONLY_PROMPT)
        self.assertIn("Do not change a design", IMAGE_ONLY_PROMPT)


if __name__ == "__main__":
    unittest.main()
