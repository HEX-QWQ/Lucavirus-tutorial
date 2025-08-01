import torch
from torch.utils.data import Dataset, DataLoader
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from model import EmbeddingEncoder
import csv
import pandas as pd
from pathlib import Path

class LucaDownstreamFileDataset(Dataset):
    """
    Custom dataset class for loading multiple CSV/TSV files from structured folders.
    Supports both single-sequence and molecular interaction tasks with automatic format detection.
    Now uses the decoupled EmbeddingCacheManager for caching.
    
    Expected folder structure:
    dataset_folder/
    ├── train/
    │   ├── data1.csv
    │   ├── data2.tsv
    │   └── ...
    ├── dev/           (optional)
    │   └── ...
    ├── test/          (optional)
    │   └── ...
    └── label.txt      (for classification tasks)
    
    Data formats:
    - Single sequence: seq_id, seq_type, seq, label
    - Molecular interaction: seq_id_a, seq_type_a, seq_a, seq_id_b, seq_type_b, seq_b, [seq_id_c, ...], label
    
    Label formats:
    - Classification: integer (class id)
    - Multi-label: python list string (e.g., "[0, 1, 2]")
    - Regression: float
    """
    
    def __init__(
        self,
        dataset_folder: str,
        split: str = "train",
        embedding_encoder: Optional[EmbeddingEncoder] = None,
        max_length: int = 4096,
        label_column: str = "label",
        in_context_learning_length: Optional[int] = None,
        **kwargs
    ):
        """
        Initialize the dataset.
        
        Args:
            dataset_folder: Path to the dataset folder
            split: Which split to load ("train", "dev", "test")
            task_type: Type of task ("classification", "regression", "multi_label")
            interaction_task: Whether this is a molecular interaction task
            embedding_encoder: EmbeddingEncoder instance for generating embeddings
            max_length: Maximum sequence length
            label_column: Name of the label column
            **kwargs: Additional arguments for embedding generation
        """
        self.dataset_folder = Path(dataset_folder)
        self.split = split
        self.embedding_encoder = embedding_encoder
        self.max_length = max_length
        self.label_column = label_column
        self.embedding_encoder_kwargs = kwargs
        self.in_context_learning_length = in_context_learning_length
        
        # Validate dataset folder structure
        self._validate_dataset_structure()
        
        # Load label mapping for classification tasks
        self.label_mapping = {}
        self.reverse_label_mapping = {}
        self.num_labels = None

        # Load data files
        self.data = self._load_data_files()
        
        # Extract sequences and labels
        self.sequences, self.seq_types, self.labels = self._process_data()
        
        print(f"Dataset initialized with {len(self.sequences)} samples")
    
    def _validate_dataset_structure(self):
        """Validate the dataset folder structure."""
        if not self.dataset_folder.exists():
            raise FileNotFoundError(f"Dataset folder not found: {self.dataset_folder}")
        
        # Check for required train folder
        train_folder = self.dataset_folder / "train"
        if not train_folder.exists():
            raise FileNotFoundError(f"Train folder not found: {train_folder}")
        
        # Check for requested split folder
        split_folder = self.dataset_folder / self.split
        if not split_folder.exists():
            raise FileNotFoundError(f"Split folder not found: {split_folder}")
        
        # Check for data files in the split folder
        data_files = self._get_data_files(split_folder)
        if not data_files:
            raise FileNotFoundError(f"No data files found in: {split_folder}")
        
        print(f"Found {len(data_files)} data files in {split_folder}")
    
    def _get_data_files(self, folder: Path) -> List[Path]:
        """Get all data files (CSV/TSV/TXT) from a folder."""
        data_files = []
        for pattern in ["*.csv", "*.tsv", "*.txt"]:
            data_files.extend(folder.glob(pattern))
        return sorted(data_files)
    
    def _detect_delimiter(self, file_path: Path) -> str:
        """Auto-detect the delimiter of a file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            # Read first few lines to detect delimiter
            sample = f.read(1024)
            
        # Try to detect delimiter using csv.Sniffer
        try:
            sniffer = csv.Sniffer()
            delimiter = sniffer.sniff(sample, delimiters=',\t;|').delimiter
            return delimiter
        except:
            # Fallback: count occurrences of common delimiters
            tab_count = sample.count('\t')
            comma_count = sample.count(',')
            semicolon_count = sample.count(';')
            
            if tab_count > comma_count and tab_count > semicolon_count:
                return '\t'
            elif comma_count > semicolon_count:
                return ','
            else:
                return ';'
    
    def _load_label_mapping(self):
        """Load label mapping from label.txt file."""
        label_file = self.dataset_folder / "label.txt"
        if not label_file.exists():
            print(f"Warning: label.txt not found in {self.dataset_folder}")
            return
        
        try:
            # Try to detect delimiter
            delimiter = self._detect_delimiter(label_file)
            
            # Load label mapping
            with open(label_file, 'r', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter=delimiter)
                for row in reader:
                    if len(row) >= 2:
                        try:
                            label_id = int(row[0])
                            label_name = row[1].strip()
                            self.label_mapping[label_id] = label_name
                            self.reverse_label_mapping[label_name] = label_id
                        except ValueError:
                            continue
            
            self.num_labels = len(self.label_mapping)
            print(f"Loaded {self.num_labels} label mappings from label.txt")
            
        except Exception as e:
            print(f"Error loading label mapping: {e}")
    
    def _load_data_files(self) -> pd.DataFrame:
        """Load and concatenate all data files from the split folder."""
        split_folder = self.dataset_folder / self.split
        data_files = self._get_data_files(split_folder)
        
        all_data = []
        
        for file_path in data_files:
            try:
                # Detect delimiter
                delimiter = self._detect_delimiter(file_path)
                
                # Load the file
                df = pd.read_csv(file_path, delimiter=delimiter, encoding='utf-8')
                
                # Add source file information
                df['_source_file'] = str(file_path.name)
                
                all_data.append(df)
                print(f"Loaded {len(df)} samples from {file_path.name}")
                
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                continue
        
        if not all_data:
            raise ValueError(f"No data files could be loaded from {split_folder}")
        
        # Concatenate all data
        combined_data = pd.concat(all_data, ignore_index=True)
        print(f"Total samples loaded: {len(combined_data)}")
        
        return combined_data
    
    def _process_data(self) -> Tuple[List, List, List]:
        """Process the loaded data and extract sequences and labels."""
        sequences = []
        seq_types = []
        labels = []
        
        for _, row in self.data.iterrows():
            try:
                if self.interaction_task:
                    # Molecular interaction task
                    seq_data, seq_type_data, label = self._process_interaction_row(row)
                    sequences.append(seq_data)
                    seq_types.append(seq_type_data)
                else:
                    # Single sequence task
                    seq_data, seq_type_data, label = self._process_single_row(row)
                    sequences.append(seq_data)
                    seq_types.append(seq_type_data)
                
                # Process label based on task type
                processed_label = self._process_label(label)
                labels.append(processed_label)
                
            except Exception as e:
                print(f"Error processing row: {e}")
                continue
        
        print(f"Processed {len(sequences)} samples successfully")
        return sequences, seq_types, labels
    
    def _process_single_row(self, row) -> Tuple[str, str, Any]:
        """Process a single sequence row."""
        # Expected columns: seq_id, seq_type, seq, label
        if 'seq' not in row or 'seq_type' not in row or self.label_column not in row:
            raise ValueError(f"Missing required columns in row: {row.to_dict()}")
        
        sequence = str(row['seq']).strip()
        seq_type = str(row['seq_type']).strip()
        label = row[self.label_column]
        
        return sequence, seq_type, label
    
    def _process_interaction_row(self, row) -> Tuple[List[str], List[str], Any]:
        """Process a molecular interaction row."""
        # Expected columns: seq_id_a, seq_type_a, seq_a, seq_id_b, seq_type_b, seq_b, [seq_id_c, ...], label
        sequences = []
        seq_types = []
        
        # Find all sequence columns (seq_a, seq_b, seq_c, ...)
        seq_columns = [col for col in row.index if col.startswith('seq_') and col != 'seq_id' and '_id' not in col and '_type' not in col]
        seq_columns = sorted(seq_columns)  # Sort to ensure consistent order
        
        if len(seq_columns) < 2:
            raise ValueError(f"Molecular interaction task requires at least 2 sequences, found: {seq_columns}")
        
        for seq_col in seq_columns:
            # Extract sequence
            sequence = str(row[seq_col]).strip()
            sequences.append(sequence)
            
            # Extract corresponding seq_type
            seq_type_col = seq_col.replace('seq_', 'seq_type_')
            if seq_type_col in row:
                seq_type = str(row[seq_type_col]).strip()
            else:
                seq_type = "prot"  # default
            seq_types.append(seq_type)
        
        label = row[self.label_column]
        
        return sequences, seq_types, label
    
    def _process_label(self, label: Any) -> Any:
        """Process label based on task type."""
        if pd.isna(label):
            return None
        
        if self.task_type == "regression":
            try:
                return float(label)
            except (ValueError, TypeError):
                return 0.0
        
        elif self.task_type == "multi_label":
            # Handle multi-label as python list string
            if isinstance(label, str):
                try:
                    # Try to evaluate as python list
                    return eval(label)
                except:
                    # If evaluation fails, try to parse as comma-separated values
                    try:
                        return [int(x.strip()) for x in label.split(',')]
                    except:
                        return []
            elif isinstance(label, (list, tuple)):
                return list(label)
            else:
                return [int(label)]
        
        else:  # classification
            try:
                return int(label)
            except (ValueError, TypeError):
                return 0
    
    def _generate_embedding(
        self,
        sequence: str,
        seq_type: str,
        max_length: int,
        **kwargs
    ) -> Optional[torch.Tensor]:
        """Get cached embedding or generate new one using cache manager."""
        if self.embedding_encoder is None:
            raise ValueError("embedding_encoder is None")
        
        # Generate new embedding
        embedding = self.embedding_encoder.encode_sequence(
            sequence=sequence,
            seq_type=seq_type,
            max_length=max_length,
            **kwargs
        )
        
        
        return embedding
    
    def get_label_info(self) -> Dict[str, Any]:
        """Get information about labels."""
        info = {
            'task_type': self.task_type,
            'num_labels': self.num_labels,
            'label_mapping': self.label_mapping,
            'reverse_label_mapping': self.reverse_label_mapping
        }
        
        if self.labels:
            if self.task_type == "regression":
                info['label_stats'] = {
                    'min': min(self.labels),
                    'max': max(self.labels),
                    'mean': sum(self.labels) / len(self.labels)
                }
            elif self.task_type == "multi_label":
                # Count label frequencies
                label_counts = {}
                for label_list in self.labels:
                    if label_list:
                        for label in label_list:
                            label_counts[label] = label_counts.get(label, 0) + 1
                info['label_counts'] = label_counts
            else:  # classification
                label_counts = {}
                for label in self.labels:
                    label_counts[label] = label_counts.get(label, 0) + 1
                info['label_counts'] = label_counts
        
        return info
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        """Get item by index."""
        # Generate embeddings on-the-fly (with caching via cache manager)
        if self.embedding_encoder is None:
            raise ValueError("embedding_encoder is None but is required for embedding generation")
        
        embeddings = self._generate_embedding(
            sequence=self.sequences[idx],
            seq_type=self.seq_types[idx],
            max_length=self.max_length,
            **self.embedding_encoder_kwargs
        )
        
        item = {
            'embeddings': embeddings,
            'sequences': self.sequences[idx],
            'seq_types': self.seq_types[idx],
            'labels': self.labels[idx] if self.labels else None,
            'index': idx
        }
        
        return item
    
    def _default_collate_fn(self, batch):
        """Default collate function for batching."""
        if not batch:
            return {}
        
        # Separate the different components
        embeddings = [item['embeddings'] for item in batch]
        sequences = [item['sequences'] for item in batch]
        seq_types = [item['seq_types'] for item in batch]
        labels = [item['labels'] for item in batch if item['labels'] is not None]
        indices = [item['index'] for item in batch]
        # Handle embeddings
        # For single sequence tasks
        if embeddings and embeddings[0] is not None:
            # Move to CPU for worker safety
            valid_embeddings = [emb.cpu() for emb in embeddings if emb is not None]
            if not valid_embeddings:
                batched_embeddings = None
                batched_attention_masks = None
            else:
                # Pad sequences to same length
                max_len = max(emb.shape[0] for emb in valid_embeddings)
                padded_embeddings = []
                attention_masks = []
                
                for emb in embeddings:
                    if emb is not None:
                        emb = emb.cpu()  # Ensure on CPU
                        if emb.shape[0] < max_len:
                            padding = torch.zeros(
                                max_len - emb.shape[0],
                                emb.shape[1],
                                dtype=emb.dtype,
                                device='cpu'
                            )
                            padded_emb = torch.cat([emb, padding], dim=0)
                            # print('passing this line 2518')
                            attention_mask = torch.cat([
                                torch.ones(emb.shape[0], dtype=torch.float32, device='cpu'),
                                torch.zeros(max_len - emb.shape[0], dtype=torch.float32, device='cpu')
                            ])
                        else:
                            padded_emb = emb
                            attention_mask = torch.ones(emb.shape[0], dtype=torch.float32, device='cpu')
                            
                        attention_mask = torch.cat([
                            torch.ones(self.in_context_learning_length, dtype=torch.float32, device='cpu'),
                            attention_mask
                        ])
                        padded_embeddings.append(padded_emb)
                        attention_masks.append(attention_mask)
                
                batched_embeddings = torch.stack(padded_embeddings) if padded_embeddings else None
                batched_attention_masks = torch.stack(attention_masks) if attention_masks else None
        else:
            batched_embeddings = None
            batched_attention_masks = None
        
        # Handle labels
        batched_labels = None
        
        if labels:
            batched_labels = torch.tensor(labels, dtype=torch.float32)
        
        return {
            'embeddings': batched_embeddings,
            'attention_mask': batched_attention_masks,
            'labels': batched_labels,
            'sequences': sequences,
            'seq_types': seq_types,
            'indices': indices
        }
    