"""Test-only original-request cancellation after real daemon submit replies.

The metadata relay never substitutes a native response or owns a resource.
Blocking here is an intentional test barrier, outside the business event loop.
"""
import json
import threading


class LandingCancellation:
    def __init__(self, harness, control, participants):
        self.harness, self.control = harness, control
        self.participants = participants
        self.condition = threading.Condition()
        self.armed = False
        self.submissions = []
        self.observations = []
        self.finished = False
        self.failure = None

    def arm(self):
        with self.condition:
            assert not self.armed and not self.submissions
            self.armed = True

    def after_response(self, message, reply):
        request = message.get('request', {})
        if not isinstance(request, dict) or request.get('operation') != 'submit_frozen_request_landing_v1':
            return
        with self.condition:
            if not self.armed:
                return
            # Keep the exact server response as evidence. A rejected submit
            # cannot serve as the post-submission witness.
            if reply.get('status') == 'error':
                raise AssertionError(('landing submission rejected', reply))
            self.submissions.append(request)
            print('D_LANDING_SUBMITTED_ACK', json.dumps(dict(request=request, reply=reply)), flush=True)
            if len(self.submissions) == self.participants:
                try:
                    unique = {}
                    for item in self.submissions:
                        owner, rid = item['owner'], item['request']
                        key = (owner['epoch'], owner['id'], rid)
                        unique[key] = (owner, rid)
                        status = self.harness.call(self.control, 'transfer', request=dict(
                            operation='poll_request', owner=owner, request=rid,
                            operation_ids=[item['operation_id']]))
                        self.observations.append(status)
                        print('D_LANDING_BEFORE_CANCEL', json.dumps(status), flush=True)
                    for owner, rid in unique.values():
                        receipt = self.harness.call(self.control, 'transfer', request=dict(
                            operation='cancel_request', owner=owner, request=rid))
                        print('D_LANDING_ORIGINAL_REQUEST_CANCEL', json.dumps(receipt), flush=True)
                except BaseException as error:
                    self.failure = error
                finally:
                    self.armed = False
                    self.finished = True
                    self.condition.notify_all()
            elif not self.condition.wait_for(lambda: self.finished, timeout=30):
                raise TimeoutError('not all D landing submissions acknowledged')
            if self.failure:
                raise self.failure
