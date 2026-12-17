from dev_io import Dev, parser

a = parser().parse_args()
assert a.smoke
d = Dev(a)
cal = d.standard()
print(d.meta)
print(
    [
        (x["action"], x["text"][:64])
        for x in d.live([r["question"] for r in d.rows["tq"]], cal)
    ]
)
