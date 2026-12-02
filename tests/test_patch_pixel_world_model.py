"""Small interface and regression checks for the pixel prediction comparison."""

import unittest

import torch

from learning.patch_world_model import LatentMapStats, action_planes, plan_action, predicted_mask


class PixelWorldModelTests(unittest.TestCase):
    def test_pixel_transition_starts_as_identity_and_can_learn(self):
        from learning.patch_pixel_world_model import PixelWorldModel

        model = PixelWorldModel(history=False)
        image = torch.rand(2, 3, 16, 16)
        action = torch.zeros(2, 10, 16, 16)
        predicted = model(image, action)
        self.assertEqual(tuple(predicted.shape), tuple(image.shape))
        torch.testing.assert_close(predicted, image)

        loss = (predicted - torch.zeros_like(image)).square().mean()
        loss.backward()
        self.assertGreater(model.out[-1].weight.grad.abs().sum().item(), 0)

    def test_pixel_mask_callback_keeps_the_existing_planner_rule(self):
        class SimpleWorldModel:
            def __call__(self, z, act, memory):
                return z - act[:, :1]

        class SimpleDecoder:
            def __call__(self, z):
                return z[:, 0]

        wm, dec = SimpleWorldModel(), SimpleDecoder()
        stats = LatentMapStats(torch.tensor([0.0]), torch.tensor([1.0]))
        z = torch.full((1, 1, 1, 1), 2.0)
        layout = torch.zeros(1, 1, dtype=torch.long)
        onehot = torch.ones(1, 1, 1)
        args = (wm, dec, stats, z, None, layout, onehot, (1, 1), 1.0)
        original_action, original_plan = plan_action(*args)

        def predict_for_actions(actions, memory):
            return predicted_mask(wm, dec, stats, z.expand(len(actions), -1, -1, -1),
                                  action_planes(actions, layout), memory)

        callback_action, callback_plan = plan_action(*args, predict_mask_fn=predict_for_actions)
        torch.testing.assert_close(torch.from_numpy(callback_action), torch.from_numpy(original_action))
        torch.testing.assert_close(torch.from_numpy(callback_plan["gain"]),
                                   torch.from_numpy(original_plan["gain"]))

    def test_identity_rgb_prediction_uses_the_same_frozen_reader(self):
        from learning.patch_models import SpatialDecoder, SpatialEncoder
        from learning.patch_pixel_world_model import PixelWorldModel, predicted_pixel_mask

        encoder, decoder = SpatialEncoder().eval(), SpatialDecoder().eval()
        wm = PixelWorldModel(history=False).eval()
        raw = torch.randint(0, 256, (1, 128, 128, 3), dtype=torch.uint8)
        image = raw.permute(0, 3, 1, 2).float() / 255.0
        action = torch.zeros(1, 10, 128, 128)
        with torch.no_grad():
            actual = predicted_pixel_mask(wm, encoder, decoder, image, action)
            expected = torch.sigmoid(decoder(encoder(raw)))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_saved_noisy_pixels_match_the_latents_used_for_history(self):
        from learning.patch_models import SpatialEncoder
        from scripts.train_patch_world_model import encode_frames

        encoder = SpatialEncoder().eval()
        raw = torch.randint(0, 256, (2, 128, 128, 3), dtype=torch.uint8).numpy()
        with torch.no_grad():
            z, observed = encode_frames(encoder, raw, torch.device("cpu"),
                                        torch.Generator().manual_seed(7), batch=1,
                                        return_noisy=True)
            expected = encoder(torch.from_numpy(observed))
        torch.testing.assert_close(z, expected)


if __name__ == "__main__":
    unittest.main()
