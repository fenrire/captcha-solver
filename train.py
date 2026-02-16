import glob
from captcha_solver import Trainer, SolverConfig

config = SolverConfig(
    epochs=500,
    batch_size=16,
    augment=False,
    early_stopping=True,
    patience=80,
    scheduler="none",
    device="cpu",
    seed=42,
)

trainer = Trainer(config)
images = glob.glob("data/train/*.png")
print(f"Training with {len(images)} images")
trainer.fit(images)
trainer.save("model.pt")
print("Model saved to model.pt")
