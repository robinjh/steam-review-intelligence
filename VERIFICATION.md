# Local verification

Publication snapshot tested on 2026-12-26. The commands ran in a separate copy with GPU execution disabled; saved GPU results are validated arithmetically rather than rerun.

| Check | Exit |
|---|---:|
| `-B validate_public.py` | 0 |
| `-B -c import complaints; a=complaints.detect("최적화가 너무 안 돼서 프레임이 계속 떨어진다."); b=complaints.detect("최적화가 잘 돼서 프레임이 안정적으로 유지된다."); assert isinstance(a,list) and isinstance(b,list); print("Synthetic rule smoke PASS")` | 0 |

All listed checks passed. This is not a remote CI result or independent production validation. Original inputs remain private.
