import unittest
from unittest.mock import patch

from charlock.constraints import CharLockConfig
from charlock.inference import load_decoder


class BaseModelTest(unittest.TestCase):
    def test_base_model_loads_without_an_adapter(self):
        with (patch('transformers.AutoTokenizer.from_pretrained') as load_tokenizer,
              patch('transformers.AutoModelForCausalLM.from_pretrained') as load_model,
              patch('huggingface_hub.snapshot_download') as download_adapter,
              patch('peft.PeftModel.from_pretrained') as load_adapter,
              patch('charlock.inference.Decoder') as decoder_class):
            load_tokenizer.return_value.encode.return_value = [151643]
            decoder, digest = load_decoder(CharLockConfig(), device='cpu', offline=True)

        load_model.assert_called_once()
        download_adapter.assert_not_called()
        load_adapter.assert_not_called()
        self.assertIs(decoder, decoder_class.return_value)
        self.assertIsNone(digest)
