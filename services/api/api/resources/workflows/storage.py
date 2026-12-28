"""
Firestore reads and writes for workflows and their nodes.

The nodes are a subcollection of the workflow document. Firestore does not
delete a subcollection with its parent document, so every delete of a workflow
must go through ``delete_workflow_documents``.
"""

import json

from google.cloud import firestore
from google.cloud.firestore import AsyncDocumentReference, AsyncTransaction

from api.db.documents import firestore_client
from lib.config import WORKFLOWS_COLLECTION

NODES_COLLECTION = "nodes"
# Each edit locks the workflow document, so edits that arrive together wait for
# each other and retry. The library's default of 5 tries is too few for that.
_MAX_ATTEMPTS = 10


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


async def delete_workflow_documents(ref: AsyncDocumentReference) -> None:
    """Delete a workflow and its nodes, and keep the results of the nodes."""

    @firestore.async_transactional
    async def _delete(transaction: AsyncTransaction) -> None:
        # Reading the workflow locks it, so no node can be added meanwhile.
        await ref.get(transaction=transaction)
        nodes = await ref.collection(NODES_COLLECTION).get(transaction=transaction)
        for node in nodes:
            transaction.delete(node.reference)
        transaction.delete(ref)

    await _delete(firestore_client.transaction(max_attempts=_MAX_ATTEMPTS))
