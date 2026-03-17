import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
import logging

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                          batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

class DLModelBuilder:
    def __init__(self, input_size, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = LSTMModel(input_size).to(device)
        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), 
                                        lr=0.001, 
                                        weight_decay=1e-5)

    def train(self, train_loader, test_loader, epochs=10, model_name="dl_model"):
        best_acc = 0.0
        metrics = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
        
        for epoch in range(epochs):
            # Обучение
            self.model.train()
            train_loss, correct, total = 0.0, 0, 0
            
            for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                
                train_loss += loss.item()
                predicted = (outputs > 0.5).float()
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
            
            # Валидация
            val_loss, val_acc = self._evaluate(test_loader)
            
            # Сохранение метрик
            metrics['train_loss'].append(train_loss / len(train_loader))
            metrics['train_acc'].append(correct / total)
            metrics['val_loss'].append(val_loss)
            metrics['val_acc'].append(val_acc)
            
            # Логирование
            logging.info(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {metrics['train_loss'][-1]:.4f} | "
                f"Train Acc: {metrics['train_acc'][-1]:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )
            
            # Сохранение лучшей модели
            if val_acc > best_acc:
                best_acc = val_acc
                self.save_model(f"models/{model_name}_best.pth")
        
        # Финализация
        self._plot_metrics(metrics)
        self.save_model(f"models/{model_name}_final.pth")
        return best_acc

    def _evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()
                
                predicted = (outputs > 0.5).float()
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        
        return total_loss / len(loader), correct / total

    def _plot_metrics(self, metrics):
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(metrics['train_loss'], label='Train')
        plt.plot(metrics['val_loss'], label='Validation')
        plt.title('Loss Curve')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(metrics['train_acc'], label='Train')
        plt.plot(metrics['val_acc'], label='Validation')
        plt.title('Accuracy Curve')
        plt.legend()
        
        plt.savefig('dl_training_metrics.png')
        plt.close()

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)
