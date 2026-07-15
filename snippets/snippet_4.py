# Interfaz de la política
class RynnPolicy(nn.Module):
    def __init__(self, world_model, action_head):
        self.world = world_model       # congelado o LoRA
        self.head = action_head        # entrenable

    def forward(self, obs_rgb, obs_depth, text, k=4):
        latents = self.world.encode_to_step(obs_rgb, obs_depth, text, k=k)
        return self.head(latents)      # chunk de acciones EE