"""
Improved ChromaDB Retriever with better performance, error handling, and persistence.

Key improvements:
- Uses PersistentClient for data persistence
- Optimized type conversion using ast.literal_eval
- Batch operations for bulk additions
- Better error handling and validation
- Performance optimizations (caching collection count)
- Transaction support preparation
- Improved metadata serialization
"""

from typing import List, Dict, Any, Optional
import json
import ast
import logging
from pathlib import Path
import tempfile
import atexit
from datetime import datetime

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)


def simple_tokenize(text):
    """Simple tokenization using NLTK"""
    return word_tokenize(text)


def _clone_collection(
    src: chromadb.Collection,
    dest: chromadb.Collection,
    batch_size: int = 100
):
    """
    Copies one ChromaDB collection to another.
    Optimized with larger batch size.
    
    Args:
        src: Source collection
        dest: Destination collection
        batch_size: Number of documents to copy per batch (increased to 100)
    """
    existing_count = src.count()
    logger.info(f"Cloning {existing_count} documents from {src.name} to {dest.name}")
    
    for i in range(0, existing_count, batch_size):
        try:
            batch = src.get(
                include=["metadatas", "documents", "embeddings"],
                limit=batch_size,
                offset=i
            )
            dest.add(
                ids=batch["ids"],
                documents=batch["documents"],
                metadatas=batch["metadatas"],
                embeddings=batch["embeddings"]
            )
            logger.debug(f"Cloned batch {i}-{i+batch_size} of {existing_count}")
        except Exception as e:
            logger.error(f"Error cloning batch at offset {i}: {e}")
            raise


class ChromaRetriever:
    """
    Vector database retrieval using ChromaDB with PersistentClient.
    
    This base class now uses PersistentClient for better data persistence
    and reliability.
    """

    def __init__(
        self,
        collection_name: str = "memories",
        model_name: str = "all-MiniLM-L6-v2",
        directory: Optional[str] = None,
        batch_size: int = 100
    ):
        """
        Initialize ChromaDB retriever with PersistentClient.

        Args:
            collection_name: Name of the ChromaDB collection
            model_name: Sentence transformer model name
            directory: Storage directory (defaults to ./agentic_memory_db/)
            batch_size: Default batch size for bulk operations
        """
        try:
            # Setup storage directory
            if directory is None:
                directory = Path("./agentic_memory_db/")
            elif isinstance(directory, str):
                directory = Path(directory)
            
            directory.mkdir(parents=True, exist_ok=True)
            
            # Initialize PersistentClient
            self.client = chromadb.PersistentClient(
                path=str(directory),
                settings=Settings(anonymized_telemetry=False)
            )
            
            self.embedding_function = SentenceTransformerEmbeddingFunction(
                model_name=model_name
            )
            
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )
            
            self.collection_name = collection_name
            self.batch_size = batch_size
            self._cached_count = None
            self._cache_timestamp = None
            self._cache_ttl = 60  # Cache count for 60 seconds
            
            logger.info(
                f"Successfully initialized ChromaDB with collection: {collection_name} "
                f"at {directory}"
            )
            
        except Exception as e:
            logger.error(f"Error initializing ChromaDB: {e}")
            raise

    def add_document(
        self,
        document: str,
        metadata: Dict,
        doc_id: str
    ):
        """
        Add a single document to ChromaDB.

        Args:
            document: Text content to add
            metadata: Dictionary of metadata
            doc_id: Unique identifier for the document
        """
        try:
            # Input validation
            if not document or not document.strip():
                logger.warning(f"Skipping document with empty content: {doc_id}")
                return
            
            if not doc_id or not doc_id.strip():
                logger.warning("Skipping document with empty ID")
                return
            
            # Sanitize and serialize metadata
            processed_metadata = self._serialize_metadata(metadata)
            
            # Add to collection
            self.collection.add(
                documents=[document],
                metadatas=[processed_metadata],
                ids=[doc_id]
            )
            
            # Invalidate count cache
            self._invalidate_cache()
            
            logger.debug(f"Successfully added document: {doc_id}")
            
        except Exception as e:
            logger.error(f"Error adding document {doc_id}: {e}")
            raise

    def add_documents_batch(
        self,
        documents: List[str],
        metadatas: List[Dict],
        doc_ids: List[str]
    ):
        """
        Add multiple documents in a single batch operation.
        More efficient than adding one at a time.

        Args:
            documents: List of text contents
            metadatas: List of metadata dictionaries
            doc_ids: List of unique identifiers
        """
        try:
            # Validation
            if not (len(documents) == len(metadatas) == len(doc_ids)):
                raise ValueError(
                    "documents, metadatas, and doc_ids must have same length"
                )
            
            if not documents:
                logger.warning("Empty batch provided to add_documents_batch")
                return
            
            # Filter out invalid entries
            valid_docs = []
            valid_metas = []
            valid_ids = []
            
            for doc, meta, doc_id in zip(documents, metadatas, doc_ids):
                if doc and doc.strip() and doc_id and doc_id.strip():
                    valid_docs.append(doc)
                    valid_metas.append(self._serialize_metadata(meta))
                    valid_ids.append(doc_id)
            
            if not valid_docs:
                logger.warning("No valid documents in batch after filtering")
                return
            
            # Add in batches
            for i in range(0, len(valid_docs), self.batch_size):
                batch_end = min(i + self.batch_size, len(valid_docs))
                
                self.collection.add(
                    documents=valid_docs[i:batch_end],
                    metadatas=valid_metas[i:batch_end],
                    ids=valid_ids[i:batch_end]
                )
                
                logger.debug(
                    f"Added batch {i//self.batch_size + 1}: "
                    f"{batch_end - i} documents"
                )
            
            # Invalidate count cache
            self._invalidate_cache()
            
            logger.info(f"Successfully added {len(valid_docs)} documents in batch")
            
        except Exception as e:
            logger.error(f"Error in batch add: {e}")
            raise

    def update_document(
        self,
        doc_id: str,
        document: Optional[str] = None,
        metadata: Optional[Dict] = None
    ):
        """
        Update an existing document's content and/or metadata.

        Args:
            doc_id: ID of document to update
            document: New text content (optional)
            metadata: New metadata (optional)
        """
        try:
            # Check if document exists
            existing = self.collection.get(ids=[doc_id])
            if not existing['ids']:
                logger.warning(f"Document {doc_id} not found for update")
                return False
            
            # Prepare update parameters
            update_params = {"ids": [doc_id]}
            
            if document is not None:
                update_params["documents"] = [document]
            
            if metadata is not None:
                update_params["metadatas"] = [self._serialize_metadata(metadata)]
            
            # Perform update
            self.collection.update(**update_params)
            
            logger.debug(f"Successfully updated document: {doc_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating document {doc_id}: {e}")
            raise

    def delete_document(self, doc_id: str):
        """
        Delete a document from ChromaDB.

        Args:
            doc_id: ID of document to delete
        """
        try:
            # Check if document exists
            existing = self.collection.get(ids=[doc_id])
            if not existing['ids']:
                logger.warning(f"Document {doc_id} not found for deletion")
                return False
            
            self.collection.delete(ids=[doc_id])
            
            # Invalidate count cache
            self._invalidate_cache()
            
            logger.debug(f"Successfully deleted document: {doc_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting document {doc_id}: {e}")
            return False

    def search(
        self,
        query: str,
        k: int = 5,
        where: Optional[Dict] = None,
        where_document: Optional[Dict] = None
    ):
        """
        Search for similar documents with optional filtering.

        Args:
            query: Query text
            k: Number of results to return
            where: Filter on metadata
            where_document: Filter on document content

        Returns:
            Dict with documents, metadatas, ids, and distances
        """
        try:
            # Input validation
            if not query or not query.strip():
                logger.warning("Empty query provided to search")
                return self._empty_search_results()
            
            if k <= 0:
                logger.warning(f"Invalid k value: {k}, using default 5")
                k = 5
            
            # Check collection has documents
            collection_count = self.get_count()
            if collection_count == 0:
                logger.info("No documents in collection for search")
                return self._empty_search_results()
            
            # Adjust k if larger than available documents
            k = min(k, collection_count)
            
            # Build query parameters
            query_params = {
                "query_texts": [query],
                "n_results": k
            }
            
            if where is not None:
                query_params["where"] = where
            
            if where_document is not None:
                query_params["where_document"] = where_document
            
            # Execute search
            results = self.collection.query(**query_params)
            
            # Process metadata
            results = self._convert_metadata_types_in_results(results)
            
            logger.debug(
                f"Search completed for query: '{query[:50]}...' "
                f"with {len(results.get('ids', [[]])[0])} results"
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error during search: {e}")
            return self._empty_search_results()

    def get_document(self, doc_id: str) -> Optional[Dict]:
        """
        Get a specific document by ID.

        Args:
            doc_id: Document ID

        Returns:
            Dict with document data or None if not found
        """
        try:
            result = self.collection.get(ids=[doc_id], include=["documents", "metadatas"])
            
            if not result['ids']:
                return None
            
            # Convert metadata
            if result['metadatas']:
                result['metadatas'] = [[self._convert_metadata_dict(m) for m in result['metadatas']]]
            
            return {
                'id': result['ids'][0],
                'document': result['documents'][0] if result['documents'] else None,
                'metadata': result['metadatas'][0][0] if result['metadatas'] else {}
            }
            
        except Exception as e:
            logger.error(f"Error getting document {doc_id}: {e}")
            return None

    def get_count(self, use_cache: bool = True) -> int:
        """
        Get the number of documents in the collection.
        
        Uses caching to avoid expensive count operations.

        Args:
            use_cache: Whether to use cached count (default: True)

        Returns:
            int: Number of documents
        """
        try:
            # Check cache
            if use_cache and self._is_cache_valid():
                return self._cached_count
            
            # Get fresh count
            count = self.collection.count()
            
            # Update cache
            self._cached_count = count
            self._cache_timestamp = datetime.now()
            
            return count
            
        except Exception as e:
            logger.error(f"Error getting collection count: {e}")
            return 0

    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the current collection.

        Returns:
            Dict with collection statistics
        """
        try:
            count = self.get_count()
            return {
                'name': self.collection.name,
                'count': count,
                'embedding_function': type(self.embedding_function).__name__,
                'metadata': self.collection.metadata
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {
                'name': 'unknown',
                'count': 0,
                'embedding_function': 'unknown'
            }

    def reset_collection(self) -> bool:
        """
        Reset the current collection (delete all documents).

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Get all document IDs
            all_docs = self.collection.get()
            
            if all_docs['ids']:
                self.collection.delete(ids=all_docs['ids'])
                logger.info(f"Reset collection: deleted {len(all_docs['ids'])} documents")
            else:
                logger.info("Collection was already empty")
            
            # Invalidate cache
            self._invalidate_cache()
            
            return True
            
        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            return False

    def _serialize_metadata(self, metadata: Dict) -> Dict:
        """
        Serialize metadata for ChromaDB storage.
        
        Handles complex types by converting to JSON strings.

        Args:
            metadata: Original metadata dictionary

        Returns:
            Serialized metadata dictionary
        """
        processed_metadata = {}
        
        for key, value in metadata.items():
            try:
                if value is None:
                    processed_metadata[key] = ""
                elif isinstance(value, (list, dict)):
                    processed_metadata[key] = json.dumps(value)
                elif isinstance(value, (int, float, bool)):
                    processed_metadata[key] = str(value)
                elif isinstance(value, str):
                    # Sanitize string
                    processed_metadata[key] = value[:10000]  # Limit string length
                else:
                    processed_metadata[key] = str(value)
                    
            except (TypeError, ValueError) as e:
                logger.warning(f"Error serializing metadata key {key}: {e}")
                processed_metadata[key] = str(value)
        
        return processed_metadata

    def _convert_metadata_types_in_results(self, results: Dict) -> Dict:
        """
        Convert metadata types in search results.

        Args:
            results: Raw results from ChromaDB

        Returns:
            Results with properly typed metadata
        """
        if not results or 'metadatas' not in results:
            return results
        
        if not results.get('metadatas'):
            return results
        
        # Process nested structure
        for query_metadatas in results['metadatas']:
            if isinstance(query_metadatas, list):
                for i, metadata_dict in enumerate(query_metadatas):
                    if isinstance(metadata_dict, dict):
                        query_metadatas[i] = self._convert_metadata_dict(
                            metadata_dict
                        )
        
        return results

    def _convert_metadata_dict(self, metadata: Dict) -> Dict:
        """
        Convert metadata values from strings to appropriate types.
        
        Uses ast.literal_eval for safe type conversion.

        Args:
            metadata: Metadata dictionary with string values

        Returns:
            Metadata dictionary with proper types
        """
        converted = {}
        
        for key, value in metadata.items():
            if not isinstance(value, str):
                converted[key] = value
                continue
            
            try:
                # Use ast.literal_eval for safe evaluation
                converted[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                # Keep as string if conversion fails
                converted[key] = value
        
        return converted

    def _empty_search_results(self) -> Dict:
        """Return empty search results structure"""
        return {
            'ids': [[]],
            'metadatas': [[]],
            'documents': [[]],
            'distances': [[]]
        }

    def _is_cache_valid(self) -> bool:
        """Check if cached count is still valid"""
        if self._cached_count is None or self._cache_timestamp is None:
            return False
        
        age = (datetime.now() - self._cache_timestamp).total_seconds()
        return age < self._cache_ttl

    def _invalidate_cache(self):
        """Invalidate the cached count"""
        self._cached_count = None
        self._cache_timestamp = None


class PersistentChromaRetriever(ChromaRetriever):
    """
    Persistent ChromaDB client/retriever with extended functionality.
    
    This class is now mostly equivalent to ChromaRetriever since the base
    class uses PersistentClient, but it's kept for backward compatibility
    and to add the 'extend' parameter functionality.
    """

    def __init__(
        self,
        directory: Optional[str] = None,
        collection_name: str = "memories",
        model_name: str = "all-MiniLM-L6-v2",
        extend: bool = False,
        batch_size: int = 100
    ):
        """
        Initialize persistent ChromaDB retriever.

        Args:
            directory: Directory path for ChromaDB storage. Defaults to
                '~/.chromadb' if None.
            collection_name: Name of the ChromaDB collection.
            model_name: SentenceTransformer model name for embeddings.
            extend: If True, allows initializing from existing collection.
                If False, raises error if collection exists.
            batch_size: Default batch size for bulk operations
        """
        # Setup directory
        if directory is None:
            directory = Path.home() / '.chromadb'
            directory.mkdir(parents=True, exist_ok=True)
        elif isinstance(directory, str):
            directory = Path(directory)

        try:
            directory.resolve(strict=True)
        except FileNotFoundError:
            directory.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise ValueError(f'Error accessing directory: {e}')

        # Initialize client
        self.client = chromadb.PersistentClient(
            path=str(directory),
            settings=Settings(anonymized_telemetry=False)
        )
        
        self.embedding_function = SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )

        # Check if collection exists
        existing_collections = [col.name for col in self.client.list_collections()]

        if collection_name in existing_collections:
            if extend:
                self.collection = self.client.get_collection(
                    name=collection_name
                )
                logger.info(f"Extended existing collection: {collection_name}")
            else:
                raise ValueError(
                    f"Collection '{collection_name}' already exists. "
                    "Use extend=True to add to it."
                )
        else:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )
            logger.info(f"Created new collection: {collection_name}")

        self.collection_name = collection_name
        self.batch_size = batch_size
        self._cached_count = None
        self._cache_timestamp = None
        self._cache_ttl = 60


class CopiedChromaRetriever(PersistentChromaRetriever):
    """
    ChromaDB retriever that creates a copy of an existing collection
    in a temporary ChromaDB instance.
    
    Useful for creating isolated copies of shared starting memory collections.
    """

    def __init__(
        self,
        directory: Optional[str] = None,
        collection_name: str = "memories",
        model_name: str = "all-MiniLM-L6-v2",
        _dest_collection_name: Optional[str] = None,
        _copy_batch_size: int = 100,
    ):
        """
        Initialize the CopiedChromaDB retriever.

        Args:
            directory: Directory path for source ChromaDB storage.
            collection_name: Name of the source ChromaDB collection to copy.
            model_name: SentenceTransformer model name for embeddings.
            _dest_collection_name: Optional name for destination collection.
            _copy_batch_size: Number of documents to copy per batch.
        """
        self.embedding_function = SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )

        # Ensure source is valid
        if directory is None:
            directory = Path.home() / '.chromadb'
            directory.mkdir(parents=True, exist_ok=True)
        elif isinstance(directory, str):
            directory = Path(directory)

        self._src_client = chromadb.PersistentClient(
            path=str(directory),
            settings=Settings(anonymized_telemetry=False)
        )

        # Verify source collection exists
        existing_collections = [
            col.name for col in self._src_client.list_collections()
        ]
        
        if collection_name not in existing_collections:
            raise ValueError(
                f"Collection '{collection_name}' to be copied does not exist."
            )

        self._src = self._src_client.get_collection(name=collection_name)

        # Create temporary directory for destination
        try:
            self._tmpdir = tempfile.TemporaryDirectory(
                prefix='chromadb_ephemeral_'
            )
            self._tmp_path = Path(self._tmpdir.name)
            
            self._dst_client = chromadb.PersistentClient(
                path=str(self._tmp_path),
                settings=Settings(anonymized_telemetry=False)
            )
            
            self.collection_name = (
                _dest_collection_name
                or f"{collection_name}__clone"
            )
            
            self.collection = self._dst_client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_function,
                metadata=self._src.metadata
            )
            
        except Exception as e:
            raise ValueError(f"Error creating temporary ChromaDB: {e}")

        # Clone the collection
        try:
            _clone_collection(
                src=self._src,
                dest=self.collection,
                batch_size=_copy_batch_size,
            )
            logger.info(
                f"Successfully cloned collection {collection_name} "
                f"to {self.collection_name}"
            )
        except Exception as e:
            raise ValueError(f"Error cloning ChromaDB collection: {e}")

        # Initialize cache
        self.batch_size = _copy_batch_size
        self._cached_count = None
        self._cache_timestamp = None
        self._cache_ttl = 60

        # Register cleanup
        atexit.register(self.close)

    def close(self):
        """Cleanup temporary directory."""
        try:
            self._dst_client.delete_collection(self.collection_name)
            logger.debug(f"Deleted temporary collection: {self.collection_name}")
        except Exception as e:
            logger.warning(f"Error deleting temporary collection: {e}")
        
        try:
            self._tmpdir.cleanup()
            logger.debug("Cleaned up temporary directory")
        except Exception as e:
            logger.warning(f"Error cleaning up temporary directory: {e}")

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Context manager exit"""
        self.close()