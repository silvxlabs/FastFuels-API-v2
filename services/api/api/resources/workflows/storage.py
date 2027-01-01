"""
Firestore reads and writes for workflows and their nodes.

The nodes are a subcollection of the workflow document. Firestore does not
delete a subcollection with its parent document, so every delete of a workflow
must go through ``delete_workflow_documents``.
"""

import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException, status
from google.api_core.exceptions import Aborted
from google.api_core.retry import AsyncRetry
from google.cloud import firestore
from google.cloud.firestore import AsyncDocumentReference, AsyncTransaction

from api.db.documents import firestore_client
from lib.config import WORKFLOWS_COLLECTION

NODES_COLLECTION = "nodes"


def _lost_to_another_edit(error: Exception) -> bool:
    """Whether Firestore stopped a transaction to let another one finish.

    A read that loses raises ``Aborted``. A commit that loses is tried again by
    the library, without a pause, and then raises a ``ValueError`` from it.
    """
    return isinstance(error, Aborted) or isinstance(error.__cause__, Aborted)


# Edits of one workflow that arrive together all lock its document, so some of
# them lose. The growing, random pause lets them finish one after another.
_RETRY_LOST_EDIT = AsyncRetry(
    predicate=_lost_to_another_edit, initial=0.1, maximum=2, timeout=20
)


def workflow_ref(workflow_id: str) -> AsyncDocumentReference:
    return firestore_client.collection(WORKFLOWS_COLLECTION).document(workflow_id)


def _encode_node(node: dict) -> dict:
    """The document of a node, or of the fields of it that change.

    The body is stored as text, because Firestore cannot store every JSON value,
    such as a list inside a list.
    """
    if "body" not in node:
        return node
    return {**node, "body": json.dumps(node["body"], allow_nan=False)}


def _decode_node(document: dict) -> dict:
    if "body" not in document:
        return document
    return {**document, "body": json.loads(document["body"])}


async def create_workflow_documents(workflow: dict, nodes: list[dict]) -> None:
    """Write a workflow and all its nodes, or nothing."""
    ref = workflow_ref(workflow["id"])
    batch = firestore_client.batch()
    batch.set(ref, workflow)
    for node in nodes:
        batch.set(
            ref.collection(NODES_COLLECTION).document(node["id"]), _encode_node(node)
        )
    await batch.commit()


async def read_nodes(
    ref: AsyncDocumentReference,
    fields: list[str] | None = None,
    transaction: AsyncTransaction | None = None,
) -> list[dict]:
    """The nodes of a workflow, with only ``fields`` if they are given."""
    query = ref.collection(NODES_COLLECTION)
    if fields is not None:
        query = query.select(fields)
    snapshots = await query.get(transaction=transaction)
    return [_decode_node(snapshot.to_dict()) for snapshot in snapshots]


async def read_node(
    ref: AsyncDocumentReference, node_id: str, transaction: AsyncTransaction
) -> dict:
    """One node of a workflow. Raises a 404 if the workflow does not have it."""
    node = ref.collection(NODES_COLLECTION).document(node_id)
    snapshot = await node.get(transaction=transaction)
    if not snapshot.exists:
        raise _not_found(f"workflows/{ref.id}/nodes/{node_id}")
    return _decode_node(snapshot.to_dict())


async def saved_node(ref: AsyncDocumentReference, node_id: str) -> dict:
    """One node of a workflow as it is saved now. Empty if the node is gone."""
    snapshot = await ref.collection(NODES_COLLECTION).document(node_id).get()
    return _decode_node(snapshot.to_dict() or {})


def _same_json(a: Any, b: Any) -> bool:
    """Whether two JSON values are equal. In Python, but not in JSON, 1 is True."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_json(a[key], b[key]) for key in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same_json, a, b))
    return isinstance(a, bool) == isinstance(b, bool) and a == b


def node_changes(saved: dict, sent: dict) -> dict:
    """The fields of ``sent`` whose value differs from the saved node."""
    return {
        field: value
        for field, value in sent.items()
        if not _same_json(saved[field], value)
    }


def create_node(
    ref: AsyncDocumentReference, node: dict, transaction: AsyncTransaction
) -> None:
    document = ref.collection(NODES_COLLECTION).document(node["id"])
    transaction.create(document, _encode_node(node))


def update_node(
    ref: AsyncDocumentReference,
    node_id: str,
    changes: dict,
    transaction: AsyncTransaction,
) -> None:
    """Change only the fields in ``changes``."""
    document = ref.collection(NODES_COLLECTION).document(node_id)
    transaction.update(document, _encode_node(changes))


def delete_node(
    ref: AsyncDocumentReference, node_id: str, transaction: AsyncTransaction
) -> None:
    transaction.delete(ref.collection(NODES_COLLECTION).document(node_id))


def _not_found(document: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Document not found: {document}",
    )


async def _run_transaction[T](work: Callable[[AsyncTransaction], Awaitable[T]]) -> T:
    """Run ``work`` in a transaction, again each time that another one wins."""

    async def attempt() -> T:
        return await firestore.async_transactional(work)(firestore_client.transaction())

    return await _RETRY_LOST_EDIT(attempt)()


async def edit_nodes[T](
    ref: AsyncDocumentReference,
    edit: Callable[[AsyncTransaction, datetime], Awaitable[T]],
    workflow_changes: dict | None = None,
) -> T:
    """Run ``edit`` alone on the nodes of a workflow, in one transaction.

    The workflow document is the lock: every edit reads it and then updates its
    ``modified_on``. Without it, two edits that are each valid could together
    make a loop, or add a node to a workflow that is being deleted.

    ``edit`` gets the transaction and the time of the edit. It must do its reads
    before its writes, and it can run more than once. ``workflow_changes`` are
    fields of the workflow itself, saved in the same transaction.
    """

    async def _edit(transaction: AsyncTransaction) -> T:
        workflow = await ref.get(transaction=transaction)
        if not workflow.exists:
            raise _not_found(f"workflows/{ref.id}")
        now = datetime.now(UTC)
        result = await edit(transaction, now)
        transaction.update(ref, {**(workflow_changes or {}), "modified_on": now})
        return result

    return await _run_transaction(_edit)


async def update_node_if(
    ref: AsyncDocumentReference,
    node_id: str,
    condition: Callable[[dict], bool],
    changes: dict,
) -> bool:
    """Change a node if it still exists and ``condition`` holds for it.

    The read and the write are one transaction. If two callers test the same
    condition, and the change ends that condition, only one of them makes the
    change. The transaction does not lock the workflow. Returns whether the
    change was made.

    ``condition`` gets the saved document, in which the body is still text.
    """
    document = ref.collection(NODES_COLLECTION).document(node_id)

    async def _update(transaction: AsyncTransaction) -> bool:
        snapshot = await document.get(transaction=transaction)
        if not snapshot.exists or not condition(snapshot.to_dict()):
            return False
        transaction.update(document, _encode_node(changes))
        return True

    return await _run_transaction(_update)


async def delete_workflow_documents(ref: AsyncDocumentReference) -> list[dict]:
    """Delete a workflow and its nodes. Returns the nodes as they were.

    The results of the nodes are not deleted here.
    """

    async def _delete(transaction: AsyncTransaction) -> list[dict]:
        # Reading the workflow locks it, so no node can be added meanwhile.
        await ref.get(transaction=transaction)
        nodes = await ref.collection(NODES_COLLECTION).get(transaction=transaction)
        for node in nodes:
            transaction.delete(node.reference)
        transaction.delete(ref)
        return [_decode_node(node.to_dict()) for node in nodes]

    return await _run_transaction(_delete)
