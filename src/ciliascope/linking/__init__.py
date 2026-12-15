"""Cilium-to-nucleus parent links and basal-body records.

``parent_assignment`` assigns each cilium its nearest nucleus and holds the
confidence and one-cilium-per-nucleus rules for those links;
``suggestion_acceptance`` and ``basal_suggestion_acceptance`` decide when a
suggested parent link or basal body is accepted. The object centroids and
nearest pixels these rules read come from :mod:`ciliascope.data.label_geometry`.
"""
