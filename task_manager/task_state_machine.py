from sqlalchemy.orm import Session
from task_manager.database import Task, TaskStatus, TaskType
from datetime import datetime, timedelta
import json
import uuid

class TaskStateMachine:
    def __init__(self, db: Session):
        self.db = db

    def create_task(self, user_id: str, task_type: TaskType, task_data: dict, webhook_url: str = None) -> Task:
        task_id = str(uuid.uuid4())
        
        task = Task(
            id=task_id,
            user_id=user_id,
            task_type=task_type,
            status=TaskStatus.SUBMITTED,
            total_items=len(task_data.get("texts", [])),
            webhook_url=webhook_url,
            task_data=json.dumps(task_data)
        )
        
        self.db.add(task)
        self.db.commit()
        self.db.refresh(task)
        return task

    def update_status(self, task_id: str, status: TaskStatus, error_message: str = None):
        task = self.db.query(Task).filter(Task.id == task_id).first()
        if task:
            task.status = status
            if status == TaskStatus.PROCESSING:
                task.started_at = datetime.utcnow()
            elif status == TaskStatus.COMPLETED:
                task.completed_at = datetime.utcnow()
                task.progress = 100.0
                task.completed_items = task.total_items
            elif status == TaskStatus.FAILED:
                task.completed_at = datetime.utcnow()
                task.error_message = error_message
            self.db.commit()

    def update_progress(self, task_id: str, completed_items: int):
        task = self.db.query(Task).filter(Task.id == task_id).first()
        if task and task.total_items > 0:
            task.completed_items = completed_items
            task.progress = (completed_items / task.total_items) * 100
            self.db.commit()

    def schedule_retry(self, task_id: str):
        task = self.db.query(Task).filter(Task.id == task_id).first()
        if task and task.retry_count < task.max_retries:
            task.retry_count += 1
            task.status = TaskStatus.RETRYING
            backoff_seconds = [10, 30, 60][min(task.retry_count - 1, 2)]
            task.next_retry_time = datetime.utcnow() + timedelta(seconds=backoff_seconds)
            self.db.commit()
            return True
        return False

    def get_task(self, task_id: str) -> Task:
        return self.db.query(Task).filter(Task.id == task_id).first()

    def get_pending_tasks(self, task_type: TaskType = None):
        query = self.db.query(Task).filter(
            Task.status.in_([TaskStatus.SUBMITTED, TaskStatus.RETRYING])
        )
        if task_type:
            query = query.filter(Task.task_type == task_type)
        
        query = query.filter(
            (Task.next_retry_time == None) | (Task.next_retry_time <= datetime.utcnow())
        )
        
        return query.all()

    def delete_task(self, task_id: str):
        task = self.db.query(Task).filter(Task.id == task_id).first()
        if task:
            self.db.delete(task)
            self.db.commit()

    def is_duplicate(self, user_id: str, task_data: dict) -> bool:
        import hashlib
        data_hash = hashlib.md5(json.dumps(task_data, sort_keys=True).encode()).hexdigest()
        recent_tasks = self.db.query(Task).filter(
            Task.user_id == user_id,
            Task.created_at >= datetime.utcnow() - timedelta(minutes=5)
        ).all()
        
        for task in recent_tasks:
            existing_data = json.loads(task.task_data)
            existing_hash = hashlib.md5(json.dumps(existing_data, sort_keys=True).encode()).hexdigest()
            if existing_hash == data_hash:
                return True
        return False