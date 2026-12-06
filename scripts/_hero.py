p="E:/Interv_project/app/templates/landing.html"
c=open(p,encoding="utf-8").read()
old='  <section class="land-hero">'
new=('  <section class="land-hero land-hero-photo" id="landHero"\n'
     '    style="background-image: url(\'{{ url_for("static", filename="images/mock-interview-hero.jpg") }}\');">')
assert old in c
c=c.replace(old,new,1)
open(p,"w",encoding="utf-8").write(c); print("ok")
