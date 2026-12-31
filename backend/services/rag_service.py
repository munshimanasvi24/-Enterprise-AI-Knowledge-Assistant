
"""
RAG (Retrieval-Augmented Generation) service.

Implements the LangChain pipeline:

    Query Rewriting -> Retriever -> Prompt Template -> LLM -> Output Parser

Features:
- Answers strictly from uploaded document context.
- Conversation memory persisted to SQLite.
- Caching for repeated questions.
- Similarity retrieval with relevance scores in one search.
- Document-level filtering for retrieval and source citations.
- Timing logs to identify slow pipeline stages.
"""

import time
import uuid
from typing import Optional, Generator

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sqlalchemy.orm import Session

from backend.config.settings import get_settings
from backend.database.db import ConversationTurnRecord, QueryLogRecord
from backend.services.embedding_service import get_embedding_service
from backend.utils.cache import get_cache
from backend.utils.logger import get_logger
from backend.utils.exceptions import LLMGenerationError, RetrievalError
from backend.models.schemas import QueryResponse, SourceChunk, TokenUsage


logger = get_logger(__name__)
settings = get_settings()


SYSTEM_PROMPT = """You are an enterprise knowledge assistant. Answer the user's
question using ONLY the context provided below, which was retrieved from the
company's uploaded documents.

Rules:
1. Only use information present in the context. Never use outside knowledge.
2. Never hallucinate or make up facts, numbers, or policy details.
3. If the context does not contain the answer, respond exactly with:
   "I couldn't find relevant information in the uploaded documents."
4. When you do answer, be concise and cite which part of the context supports it.
5. If the conversation history is relevant to interpreting the question, use it.

Context:
{context}

Conversation history:
{history}
"""


QUERY_REWRITE_PROMPT = """Rewrite the user's follow-up question into a fully
self-contained question, using the conversation history for context. If the
question is already self-contained, return it unchanged. Return ONLY the
rewritten question, nothing else.

Conversation history:
{history}

Follow-up question: {question}

Rewritten question:"""


# Approximate token pricing used for display estimates.
_PRICE_PER_1K_PROMPT = 0.000075
_PRICE_PER_1K_COMPLETION = 0.0003


class RAGService:

    def __init__(self):
        self._llm = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.google_api_key or None,
            temperature=0,
        )

        self._parser = StrOutputParser()
        self._embedding_service = get_embedding_service()
        self._cache = get_cache()

    # ---------- Conversation memory ----------

    def _load_history(
        self,
        db: Session,
        conversation_id: str,
        max_turns: int = 6,
    ) -> str:

        turns = (
            db.query(ConversationTurnRecord)
            .filter(
                ConversationTurnRecord.conversation_id == conversation_id
            )
            .order_by(ConversationTurnRecord.timestamp.desc())
            .limit(max_turns)
            .all()
        )

        turns.reverse()

        if not turns:
            return "(no prior conversation)"

        return "\n".join(
            f"{turn.role.upper()}: {turn.content}"
            for turn in turns
        )

    def _save_turn(
        self,
        db: Session,
        conversation_id: str,
        role: str,
        content: str,
    ) -> None:

        db.add(
            ConversationTurnRecord(
                conversation_id=conversation_id,
                role=role,
                content=content,
            )
        )
        db.commit()

    # ---------- Query rewriting ----------

    def _rewrite_query(
        self,
        question: str,
        history: str,
    ) -> str:

        if history == "(no prior conversation)":
            return question

        try:
            prompt = ChatPromptTemplate.from_template(
                QUERY_REWRITE_PROMPT
            )

            chain = prompt | self._llm | self._parser

            rewritten = chain.invoke({
                "history": history,
                "question": question,
            }).strip()

            return rewritten or question

        except Exception:
            logger.exception(
                "Query rewriting failed. Using original question."
            )
            return question

    # ---------- Retrieval ----------

    def _retrieve(
        self,
        question: str,
        strategy: str,
        top_k: Optional[int],
        document_ids: Optional[list[str]],
    ):

        try:
            retriever = self._embedding_service.get_retriever(
                strategy=strategy,
                top_k=top_k,
                document_ids=document_ids,
            )

            return retriever.invoke(question)

        except Exception as exc:
            logger.exception("Retrieval failed")
            raise RetrievalError(str(exc)) from exc

    def _retrieve_with_scores(
        self,
        question: str,
        k: int,
        document_ids: Optional[list[str]] = None,
    ) -> list[tuple]:

        """
        Retrieve documents and relevance scores together.

        This avoids embedding the same query twice for the
        default similarity retrieval strategy.
        """

        try:
            search_kwargs = {"k": k}

            if document_ids:
                search_kwargs["filter"] = {
                    "document_id": {"$in": document_ids}
                }

            return (
                self._embedding_service
                .vector_store
                .similarity_search_with_relevance_scores(
                    question,
                    **search_kwargs,
                )
            )

        except Exception as exc:
            logger.exception("Scored retrieval failed")
            raise RetrievalError(str(exc)) from exc

    def _score_documents(
        self,
        question: str,
        k: int,
        document_ids: Optional[list[str]] = None,
    ) -> list[tuple]:

        """
        Calculate relevance scores for MMR and hybrid retrieval.
        """

        try:
            search_kwargs = {"k": k}

            if document_ids:
                search_kwargs["filter"] = {
                    "document_id": {"$in": document_ids}
                }

            return (
                self._embedding_service
                .vector_store
                .similarity_search_with_relevance_scores(
                    question,
                    **search_kwargs,
                )
            )

        except Exception:
            logger.exception("Document scoring failed")
            return []

    # ---------- Token / cost estimation ----------

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    def _build_token_usage(
        self,
        prompt_text: str,
        completion_text: str,
    ) -> TokenUsage:

        prompt_tokens = self._estimate_tokens(prompt_text)
        completion_tokens = self._estimate_tokens(completion_text)

        cost = (
            (prompt_tokens / 1000) * _PRICE_PER_1K_PROMPT
            + (completion_tokens / 1000) * _PRICE_PER_1K_COMPLETION
        )

        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=round(cost, 6),
        )

    # ---------- Main query pipeline ----------

    def answer_query(
        self,
        db: Session,
        question: str,
        conversation_id: Optional[str],
        document_ids: Optional[list[str]],
        strategy: str,
        top_k: Optional[int],
    ) -> QueryResponse:

        start = time.perf_counter()

        conversation_id = conversation_id or str(uuid.uuid4())

        # Cache lookup
        cache_key = self._cache.make_key(
            question,
            document_ids,
            strategy,
            top_k,
        )

        if settings.enable_cache:

            cached = self._cache.get(cache_key)

            if cached is not None:

                logger.info(
                    "Cache hit for question: %s",
                    question[:60],
                )

                cached.conversation_id = conversation_id
                cached.from_cache = True

                return cached

        # Load conversation history
        stage_start = time.perf_counter()

        history = self._load_history(
            db,
            conversation_id,
        )

        logger.info(
            "Query history loaded in %.2f seconds",
            time.perf_counter() - stage_start,
        )

        # Rewrite follow-up questions if required
        stage_start = time.perf_counter()

        rewritten_question = self._rewrite_query(
            question,
            history,
        )

        logger.info(
            "Query rewriting completed in %.2f seconds",
            time.perf_counter() - stage_start,
        )

        k = top_k or settings.retrieval_top_k

        # Retrieval
        stage_start = time.perf_counter()

        if strategy == "similarity":

            scored_docs = self._retrieve_with_scores(
                rewritten_question,
                k,
                document_ids,
            )

            docs = [
                doc for doc, score in scored_docs
            ]

        else:

            docs = self._retrieve(
                rewritten_question,
                strategy,
                k,
                document_ids,
            )

            scored_docs = self._score_documents(
                rewritten_question,
                k,
                document_ids,
            )

        logger.info(
            "Document retrieval completed in %.2f seconds. "
            "Retrieved %d documents.",
            time.perf_counter() - stage_start,
            len(docs),
        )

        # Generate answer
        if not docs:

            answer = (
                "I couldn't find relevant information "
                "in the uploaded documents."
            )

            sources: list[SourceChunk] = []
            confidence = 0.0
            context = ""

        else:

            context = "\n\n---\n\n".join(
                (
                    f"[Source: {doc.metadata.get('filename')}, "
                    f"chunk {doc.metadata.get('chunk_index')}]\n"
                    f"{doc.page_content}"
                )
                for doc in docs
            )

            try:

                prompt = ChatPromptTemplate.from_messages([
                    ("system", SYSTEM_PROMPT),
                    ("human", "{question}"),
                ])

                chain = prompt | self._llm | self._parser

                stage_start = time.perf_counter()

                answer = chain.invoke({
                    "context": context,
                    "history": history,
                    "question": rewritten_question,
                })

                logger.info(
                    "Gemini answer generation completed in %.2f seconds",
                    time.perf_counter() - stage_start,
                )

            except Exception as exc:

                logger.exception("LLM generation failed")

                raise LLMGenerationError(str(exc)) from exc

            # Build source citations
            if scored_docs:

                sources = [
                    SourceChunk(
                        document_id=doc.metadata.get(
                            "document_id",
                            "unknown",
                        ),
                        filename=doc.metadata.get(
                            "filename",
                            "unknown",
                        ),
                        chunk_index=doc.metadata.get(
                            "chunk_index",
                            -1,
                        ),
                        content=doc.page_content[:500],
                        relevance_score=round(score, 4),
                    )
                    for doc, score in scored_docs
                ]

            else:

                sources = [
                    SourceChunk(
                        document_id=doc.metadata.get(
                            "document_id",
                            "unknown",
                        ),
                        filename=doc.metadata.get(
                            "filename",
                            "unknown",
                        ),
                        chunk_index=doc.metadata.get(
                            "chunk_index",
                            -1,
                        ),
                        content=doc.page_content[:500],
                        relevance_score=0.0,
                    )
                    for doc in docs
                ]

            confidence = (
                round(
                    sum(
                        source.relevance_score
                        for source in sources
                    ) / len(sources),
                    4,
                )
                if sources
                else 0.0
            )

        # Calculate latency and token usage
        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        token_usage = self._build_token_usage(
            context if docs else question,
            answer,
        )

        response = QueryResponse(
            conversation_id=conversation_id,
            answer=answer,
            sources=sources,
            confidence_score=confidence,
            latency_ms=round(latency_ms, 2),
            token_usage=token_usage,
            from_cache=False,
        )

        # Save conversation
        self._save_turn(
            db,
            conversation_id,
            "user",
            question,
        )

        self._save_turn(
            db,
            conversation_id,
            "assistant",
            answer,
        )

        # Save query analytics
        db.add(
            QueryLogRecord(
                conversation_id=conversation_id,
                question=question,
                answer=answer,
                prompt_tokens=token_usage.prompt_tokens,
                completion_tokens=token_usage.completion_tokens,
                latency_ms=latency_ms,
                confidence_score=confidence,
                from_cache=0,
            )
        )

        db.commit()

        # Cache response
        if settings.enable_cache:
            self._cache.set(
                cache_key,
                response,
            )

        logger.info(
            "Complete query pipeline finished in %.2f seconds",
            time.perf_counter() - start,
        )

        return response

    # ---------- Streaming response ----------

    def stream_answer(
        self,
        db: Session,
        question: str,
        conversation_id: Optional[str],
        document_ids: Optional[list[str]],
        strategy: str,
        top_k: Optional[int],
    ) -> Generator[str, None, None]:

        conversation_id = conversation_id or str(uuid.uuid4())

        history = self._load_history(
            db,
            conversation_id,
        )

        rewritten_question = self._rewrite_query(
            question,
            history,
        )

        k = top_k or settings.retrieval_top_k

        docs = self._retrieve(
            rewritten_question,
            strategy,
            k,
            document_ids,
        )

        if not docs:

            fallback = (
                "I couldn't find relevant information "
                "in the uploaded documents."
            )

            yield fallback

            self._save_turn(
                db,
                conversation_id,
                "user",
                question,
            )

            self._save_turn(
                db,
                conversation_id,
                "assistant",
                fallback,
            )

            return

        context = "\n\n---\n\n".join(
            doc.page_content
            for doc in docs
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ])

        chain = prompt | self._llm | self._parser

        full_answer = ""

        try:

            for token in chain.stream({
                "context": context,
                "history": history,
                "question": rewritten_question,
            }):

                full_answer += token
                yield token

        except Exception as exc:

            logger.exception("Streaming generation failed")

            raise LLMGenerationError(str(exc)) from exc

        finally:

            if full_answer:

                self._save_turn(
                    db,
                    conversation_id,
                    "user",
                    question,
                )

                self._save_turn(
                    db,
                    conversation_id,
                    "assistant",
                    full_answer,
                )

    # ---------- Conversation history API ----------

    def get_history(
        self,
        db: Session,
        conversation_id: str,
    ) -> list[ConversationTurnRecord]:

        return (
            db.query(ConversationTurnRecord)
            .filter(
                ConversationTurnRecord.conversation_id
                == conversation_id
            )
            .order_by(
                ConversationTurnRecord.timestamp.asc()
            )
            .all()
        )


# ---------- Singleton ----------

_service_instance: Optional[RAGService] = None


def get_rag_service() -> RAGService:

    global _service_instance

    if _service_instance is None:
        _service_instance = RAGService()

    return _service_instance
