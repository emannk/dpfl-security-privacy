"""pytorchexample: A Flower / PyTorch app."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.task import Net, load_data
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

from torch.utils.data import DataLoader

MALICIOUS_CLIENTS = set()  # choose which simulated clients are backdoor clients
TARGET_LABEL = 0
POISON_FRACTION = 0.2

# Flower ClientApp
app = ClientApp()

def add_backdoor_trigger(images):
    """Toy trigger: white 3x3 square in bottom-right corner."""
    images = images.clone()
    images[:, :, -3:, -3:] = 1.0
    return images


def poison_dataloader(trainloader, target_label, poison_fraction):
    poisoned_data = []

    for batch in trainloader:
        images = batch["img"].clone()
        labels = batch["label"].clone()

        batch_size = images.size(0)
        num_poison = int(batch_size * poison_fraction)

        if num_poison > 0:
            images[:num_poison] = add_backdoor_trigger(images[:num_poison])
            labels[:num_poison] = target_label

        for img, label in zip(images, labels):
            poisoned_data.append(
                {
                    "img": img,
                    "label": label,
                }
            )

    return DataLoader(
        poisoned_data,
        batch_size=trainloader.batch_size,
        shuffle=True,
    )

@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    
    trainloader, _ = load_data(partition_id, num_partitions, batch_size)

    if partition_id in MALICIOUS_CLIENTS:
        trainloader = poison_dataloader(
            trainloader,
            TARGET_LABEL,
            POISON_FRACTION,
        )
    # Call the training function
    train_loss = train_fn(
        model,
        trainloader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
    )

    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "num-examples": len(trainloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    _, valloader = load_data(partition_id, num_partitions, batch_size)

    # Call the evaluation function
    eval_loss, eval_acc = test_fn(
        model,
        valloader,
        device,
    )

    # Construct and return reply Message
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
