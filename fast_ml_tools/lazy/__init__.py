"""ЛЕГАСИ-shim: код задачи сегментации переехал в ``fast_ml_tools.tasks.segmentation``.

Модули ``fast_ml_tools.lazy.*`` сохранены как тонкие реэкспорты — старый код
продолжает работать без изменений. Новый код должен импортировать из
``fast_ml_tools.tasks.segmentation`` (или из корня: ``fast_ml_tools``).
"""
