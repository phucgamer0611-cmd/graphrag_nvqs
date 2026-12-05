CREATE CONSTRAINT document_id_unique IF NOT EXISTS
FOR (document:Document) REQUIRE document.doc_id IS UNIQUE;

CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
FOR (chunk:Chunk) REQUIRE chunk.chunk_id IS UNIQUE;

CREATE CONSTRAINT entity_id_unique IF NOT EXISTS
FOR (entity:Entity) REQUIRE entity.entity_id IS UNIQUE;

CREATE CONSTRAINT community_id_unique IF NOT EXISTS
FOR (community:Community) REQUIRE community.community_id IS UNIQUE;

CREATE VECTOR INDEX chunk_embedding_index IF NOT EXISTS
FOR (chunk:Chunk) ON (chunk.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: {{EMBED_DIM}},
  `vector.similarity_function`: 'cosine'
}};
