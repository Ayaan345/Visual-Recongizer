import unittest

from fastapi import HTTPException

from app.main import RecordPayload, TextBlock, validate_record_payload


class RecordValidationTests(unittest.TestCase):
    def test_unconfirmed_reply_suggestion_can_be_saved_without_parent(self):
        payload = RecordPayload(
            platform="instagram",
            blocks=[
                TextBlock(
                    id="r1",
                    role="reply",
                    suggested_role="reply",
                    role_confirmed=False,
                    text="That is true",
                )
            ],
        )

        validate_record_payload(payload)

    def test_confirmed_reply_requires_parent(self):
        payload = RecordPayload(
            platform="instagram",
            blocks=[
                TextBlock(
                    id="r1",
                    role="reply",
                    role_confirmed=True,
                    text="That is true",
                )
            ],
        )

        with self.assertRaises(HTTPException) as raised:
            validate_record_payload(payload)

        self.assertEqual(raised.exception.status_code, 422)

    def test_confirmed_reply_must_link_to_a_comment_or_reply(self):
        payload = RecordPayload(
            platform="instagram",
            blocks=[
                TextBlock(id="caption", role="post_caption", text="Post text"),
                TextBlock(
                    id="r1",
                    role="reply",
                    role_confirmed=True,
                    parent_id="caption",
                    text="That is true",
                ),
            ],
        )

        with self.assertRaises(HTTPException) as raised:
            validate_record_payload(payload)

        self.assertEqual(raised.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()
