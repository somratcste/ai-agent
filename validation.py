def validate_task(task):

    if not task or not task.strip():

        raise ValueError(
            "Task cannot be empty."
        )

    task = task.strip()

    if len(task) > 5000:

        raise ValueError(
            "Task is too long."
        )

    return task