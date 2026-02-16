from captcha_solver import Trainer, SolverConfig

config = SolverConfig(
    img_width=310,
    img_height=80,
    epochs=200,
    batch_size=32,
    augment=False,
    early_stopping=True,
    patience=30,
    scheduler="none",
    device="cpu",
    seed=42,
)

trainer = Trainer(config)
trainer.fit()
trainer.save("model.pt")
print("Model saved to model.pt")
