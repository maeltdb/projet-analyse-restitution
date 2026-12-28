import io
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from scripts.download import FILE_NAMES, download_dataset


def csv_response(contents: str) -> io.BytesIO:
    response = io.BytesIO(contents.encode("utf-8"))
    response.headers = Message()
    response.headers["Content-Type"] = "text/csv"
    return response


class DownloadDatasetTests(unittest.TestCase):
    def test_downloads_both_csv_files(self) -> None:
        responses = [
            csv_response("age,bp,sg,classification\n50,80,1.020,ckd\n"),
            csv_response("id,age,bp,sg\n1,60,90,1.015\n"),
        ]

        with tempfile.TemporaryDirectory() as directory:
            with patch("scripts.download.urlopen", side_effect=responses) as urlopen:
                downloaded = download_dataset(Path(directory))

            self.assertEqual(tuple(downloaded), FILE_NAMES)
            for file_name in FILE_NAMES:
                path = Path(directory) / file_name
                self.assertEqual(downloaded[file_name], path)
                self.assertTrue(path.is_file())
            self.assertEqual(urlopen.call_count, 2)
            requested_files = [
                call.args[0].full_url.rsplit("fileName=", 1)[1]
                for call in urlopen.call_args_list
            ]
            self.assertEqual(requested_files, list(FILE_NAMES))

    def test_does_not_replace_existing_files_if_a_download_is_invalid(self) -> None:
        responses = [
            csv_response("age,bp,sg,classification\n50,80,1.020,ckd\n"),
            csv_response("id,unexpected,columns\n1,value,value\n"),
        ]

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            existing_files = {
                file_name: f"existing {file_name}".encode()
                for file_name in FILE_NAMES
            }
            for file_name, contents in existing_files.items():
                (output_dir / file_name).write_bytes(contents)

            with patch("scripts.download.urlopen", side_effect=responses):
                with self.assertRaisesRegex(ValueError, "Colonnes CKD manquantes"):
                    download_dataset(output_dir)

            for file_name, contents in existing_files.items():
                self.assertEqual((output_dir / file_name).read_bytes(), contents)

            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                set(FILE_NAMES),
            )


if __name__ == "__main__":
    unittest.main()
