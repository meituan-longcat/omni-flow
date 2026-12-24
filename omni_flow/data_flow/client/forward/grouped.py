"""Read-only grouping of borrowed native guards and their completion observers.

There is no Python executor, Future, notification source or resource owner here.
Every submission advances the existing Rust owned Future. A failed member must
not make the group look complete while another member is still draining.
"""
import json


def _raise_errors(errors):
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup("native forward group failed", errors)


class NativeObserverSet:
    def __init__(self, observers, errors=()):
        self.observers = tuple(observers)
        self.errors = tuple(errors)

    def done(self):
        return all(observer.done() for observer in self.observers)

    def result(self):
        if not self.done():
            raise RuntimeError("native forward group has not physically completed")
        errors, results = list(self.errors), []
        for observer in self.observers:
            try:
                results.append(observer.result())
            except BaseException as error:
                errors.append(error)
        _raise_errors(errors)
        return tuple(results)


class GroupedWorkerGuards:
    def __init__(self, guards):
        self.guards = tuple(guards)
        if not self.guards or len({id(guard) for guard in self.guards}) != len(self.guards):
            raise ValueError("native guard group must contain distinct borrowed guards")

    def _single_pd_guard(self):
        if len(self.guards) != 1:
            raise ValueError('native PD requires explicit multi-group source/landing composition')
        return self.guards[0]

    def submit_cancel_request(self):
        return self._submit("submit_cancel_request")

    @property
    def pd_publication_owner(self):
        return self._single_pd_guard().publication_delegate

    @property
    def pd_publication_group(self):
        return json.loads(self._single_pd_guard().publication_group_json)

    def submit_prepare_frozen_child(self, slots, serving_request, epoch):
        return self._single_pd_guard().submit_prepare_frozen_child(slots, serving_request, epoch)

    def submit_complete_frozen_child(self, descriptor_json):
        return self._single_pd_guard().submit_complete_frozen_child(descriptor_json)

    def submit_prepare_frozen_children(self, slots, serving_request, epoch):
        return self._single_pd_guard().submit_prepare_frozen_children(slots, serving_request, epoch)

    def submit_prepare_pd_children(self, read_positions, slots, serving_request, epoch):
        return self._single_pd_guard().submit_prepare_pd_children(read_positions, slots, serving_request, epoch)

    def submit_prepare_pd_source(self, read_positions, slots, serving_request, epoch):
        return self._single_pd_guard().submit_prepare_pd_source(read_positions, slots, serving_request, epoch)

    def submit_complete_frozen_children(self, descriptor_json):
        return self._single_pd_guard().submit_complete_frozen_children(descriptor_json)

    def submit_prepare_frozen_source(self, slots, serving_request, epoch):
        return self._single_pd_guard().submit_prepare_frozen_source(slots, serving_request, epoch)

    def submit_frozen_landing(self, metadata_json, serving_request, epoch):
        return self._single_pd_guard().submit_frozen_landing(metadata_json, serving_request, epoch)

    def submit_landing(self, metadata_json, serving_request, epoch):
        return self._single_pd_guard().submit_landing(metadata_json, serving_request, epoch)

    def _submit(self, operation):
        observers, errors = [], []
        for guard in self.guards:
            try:
                observers.append(getattr(guard, operation)())
            except BaseException as error:
                errors.append(error)
        return NativeObserverSet(observers, errors)

    def submit_prepare(self, *, workspace_bindings=()):
        observers, errors = [], []
        for index, guard in enumerate(self.guards):
            try:
                observers.append(guard.submit_prepare(workspace_bindings=list(workspace_bindings) if index == 0 else []))
            except BaseException as error:
                errors.append(error)
        return NativeObserverSet(observers, errors)

    def submit_wait_completion(self):
        return self._submit("submit_wait_completion")

    def submit_close(self):
        return self._submit("submit_close")

    def submit_finish_private(self):
        return self._submit("submit_finish_private")

    async def call(self, operation):
        """Await each existing native Future; retain all failures until drain."""
        from omni_flow.data_flow.client.forward.handoff import native_guard_call

        errors, results = [], []
        for guard in self.guards:
            try:
                results.append(await native_guard_call(guard, operation))
            except BaseException as error:
                errors.append(error)
        _raise_errors(errors)
        return tuple(results)

    @property
    def prepared_component_slots(self):
        rows = []
        for guard in self.guards:
            value = json.loads(guard.prepared_component_slots)
            if not isinstance(value, dict) or set(value) != {"components"}:
                raise ValueError("invalid native component placement fields")
            rows.extend(value["components"])
        return json.dumps({"components": rows})
