class PyTreeMixin:
    _leaf_fields: tuple[str, ...] = ()
    _aux_fields: tuple[str, ...] = ()

    @classmethod
    def _mro_fields(cls, attr_name: str) -> tuple[str, ...]:
        fields = []
        seen = set()
        for klass in reversed(cls.__mro__):
            for name in vars(klass).get(attr_name, ()):
                if name not in seen:
                    seen.add(name)
                    fields.append(name)
        return tuple(fields)

    def tree_flatten(self):
        leaves = tuple(getattr(self, name) for name in self._mro_fields("_leaf_fields"))
        aux_data = tuple(
            getattr(self, name) for name in self._mro_fields("_aux_fields")
        )
        return leaves, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, leaves):
        obj = cls.__new__(cls)
        for name, value in zip(cls._mro_fields("_leaf_fields"), leaves):
            setattr(obj, name, value)
        for name, value in zip(cls._mro_fields("_aux_fields"), aux_data):
            setattr(obj, name, value)
        obj._post_unflatten()
        return obj

    def _post_unflatten(self):
        pass
