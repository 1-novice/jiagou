import pytest
import asyncio
from sqlalchemy.orm import Session
from task_manager.database import Task, TaskStatus, TaskType, get_db, Base, engine
from task_manager.task_state_machine import TaskStateMachine
from notifications.webhook import WebhookNotifier
from datetime import datetime, timedelta

@pytest.fixture
def db_session():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    db = next(get_db())
    yield db
    db.close()

@pytest.mark.asyncio
async def test_task_creation(db_session: Session):
    task_state_machine = TaskStateMachine(db_session)
    
    task_data = {"texts": ["test text 1", "test text 2"], "task_type": "general"}
    task = task_state_machine.create_task(
        user_id="test_user",
        task_type=TaskType.ASYNC,
        task_data=task_data
    )
    
    assert task is not None
    assert task.id is not None
    assert task.user_id == "test_user"
    assert task.task_type == TaskType.ASYNC
    assert task.status == TaskStatus.SUBMITTED
    assert task.total_items == 2
    assert task.retry_count == 0

@pytest.mark.asyncio
async def test_task_state_transitions(db_session: Session):
    task_state_machine = TaskStateMachine(db_session)
    
    task_data = {"texts": ["test"]}
    task = task_state_machine.create_task(
        user_id="test_user",
        task_type=TaskType.ASYNC,
        task_data=task_data
    )
    
    assert task.status == TaskStatus.SUBMITTED
    
    task_state_machine.update_status(task.id, TaskStatus.PROCESSING)
    task = task_state_machine.get_task(task.id)
    assert task.status == TaskStatus.PROCESSING
    assert task.started_at is not None
    
    task_state_machine.update_progress(task.id, 1)
    task = task_state_machine.get_task(task.id)
    assert task.progress == 100.0
    assert task.completed_items == 1
    
    task_state_machine.update_status(task.id, TaskStatus.COMPLETED)
    task = task_state_machine.get_task(task.id)
    assert task.status == TaskStatus.COMPLETED
    assert task.completed_at is not None

@pytest.mark.asyncio
async def test_task_retry_mechanism(db_session: Session):
    task_state_machine = TaskStateMachine(db_session)
    
    task_data = {"texts": ["test"]}
    task = task_state_machine.create_task(
        user_id="test_user",
        task_type=TaskType.ASYNC,
        task_data=task_data
    )
    
    success = task_state_machine.schedule_retry(task.id)
    assert success is True
    
    task = task_state_machine.get_task(task.id)
    assert task.status == TaskStatus.RETRYING
    assert task.retry_count == 1
    assert task.next_retry_time is not None
    assert task.next_retry_time > datetime.utcnow()
    
    success = task_state_machine.schedule_retry(task.id)
    assert success is True
    
    success = task_state_machine.schedule_retry(task.id)
    assert success is True
    
    success = task_state_machine.schedule_retry(task.id)
    assert success is False

@pytest.mark.asyncio
async def test_duplicate_detection(db_session: Session):
    task_state_machine = TaskStateMachine(db_session)
    
    task_data = {"texts": ["test text"], "task_type": "general"}
    
    task1 = task_state_machine.create_task(
        user_id="test_user",
        task_type=TaskType.ASYNC,
        task_data=task_data
    )
    
    is_duplicate = task_state_machine.is_duplicate("test_user", task_data)
    assert is_duplicate is True
    
    is_duplicate = task_state_machine.is_duplicate("other_user", task_data)
    assert is_duplicate is False

@pytest.mark.asyncio
async def test_webhook_notifier():
    notifier = WebhookNotifier()
    
    result = await notifier.send_notification(
        webhook_url="http://localhost:8080/webhook",
        task_id="test_task",
        status="completed",
        result_url="http://localhost/result"
    )
    
    assert result is False
    
    await notifier.close()

@pytest.mark.asyncio
async def test_get_pending_tasks(db_session: Session):
    task_state_machine = TaskStateMachine(db_session)
    
    task_data = {"texts": ["test"]}
    
    task1 = task_state_machine.create_task(
        user_id="test_user",
        task_type=TaskType.ASYNC,
        task_data=task_data
    )
    
    task2 = task_state_machine.create_task(
        user_id="test_user",
        task_type=TaskType.ASYNC,
        task_data=task_data
    )
    
    task_state_machine.update_status(task1.id, TaskStatus.COMPLETED)
    
    pending_tasks = task_state_machine.get_pending_tasks()
    assert len(pending_tasks) == 1
    assert pending_tasks[0].id == task2.id

@pytest.mark.asyncio
async def test_task_deletion(db_session: Session):
    task_state_machine = TaskStateMachine(db_session)
    
    task_data = {"texts": ["test"]}
    task = task_state_machine.create_task(
        user_id="test_user",
        task_type=TaskType.ASYNC,
        task_data=task_data
    )
    
    task_state_machine.delete_task(task.id)
    
    deleted_task = task_state_machine.get_task(task.id)
    assert deleted_task is None