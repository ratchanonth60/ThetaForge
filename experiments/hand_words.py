"""Words typed from general knowledge of English and wiki markup. Three coarse tiers, no counts.

An entry that ends in a mark, such as "quot;", is always followed by that mark.
"""

GLUE = """the of and to in a is was for as with by on that from at it his he are an or be this which were has
have not but its also they had their one been who can may"""

FREQUENT = """i you we her she him them there then than these those when where while what will would could should
about after against all although among another any became because before being between both called during each
early either even every first following found great group however including into known large last late later less like
long made many might more most much must name named new no now number often old only other our out over own part
people same second see several since small so some state still such system term three through time under united
until up use used uses usually very war well whether within without world year years two four five do does did
american british english french german category: quot; amp; lt; gt; image: http: www. thumb| ref city
history national century government university external links references states south north west east"""

ORDINARY = """able above according across act action active addition age ago air almost alone along already always
ancient and/or animal animals appear appears april area areas army around art article articles arts association august
author average back base based battle began begin beginning believe believed best better black blood blue body book
books born bridge brought building built business calculated capital career carried case cases cause caused central
certain chain change changes character characters chemical chief child children china chinese christian church cities
civil claim claims class classical close coast code collection college color come comes common commonly community
company complete complex computer concept condition conditions consider considered consists constitution contain contains
control council countries country course court created culture current currently data date day days death december
decided defined definition degree department described design despite developed development died difference different
difficult direct direction discovered distance district divided division done down due earth economic economy education
effect effects eight election electric element elements emperor empire end energy england established europe european
events eventually evidence example except exist existence famous family far father february few field fields fifth film
final finally find fire five follow followed food football force forces foreign form formed former forms forward
foundation founded free french frequently full function functions game games general generally given gives god good
greek ground groups had half hand head held help high higher him himself historical home house human idea important
independence independent indian individual industry influence information inside instead international internet island
islands issue itself january japan japanese jewish john july june just keep kind king kingdom knowledge land language
languages larger largest latin law laws lead leader leading league least left length letter letters level life light
limited line lines list literature little living local london lost love low lower machine main major make makes male man
march mark market material mathematics matter mean meaning means member members men method methods middle military
million minister model modern money month months moon mother movement moving museum music musical natural nature near
nearly need never next night nine nothing novel november numbers numerous object october office official once open
opened opera order organization origin original originally others outside page paper parliament particular
particularly parts party past peace perhaps period person philosophy physical physics place places plan planet plant
plants play played player players point points police political politics popular population position possible post
power powerful present president press prevent price prime principle probably problem problems process produced
product production program project property provide provided province public published purpose quite race radio railway
range rate rather reached real reason received recent recently record records red redirect region related relatively
religion religious remained research rest result results return revolution right rights rise river road roman royal rule
rules russian said science scientific sea season section seen self september series served service set seven shape
short show shows side similar simple simply single site situation six size social society software sometimes son song
sound source sources soviet space spanish speaking special species specific speed spoken standard star stars start
started states station status story street strong structure student students study style subject success successful
support surface systems take taken team technical technology television ten territory text theory therefore thing things
third thought thousands thus today together took top total town trade traditional translation treaty true type types
typically union unit upon value values variety various version view village visit volume war water way ways weapons
week western white whole whose wide widely william woman women won word words work worked working works write writer
writing written wrote york young"""

TIERS = ((GLUE, 20.0), (FREQUENT, 5.0), (ORDINARY, 1.0))


def words():
    """word -> weight. A word typed twice keeps its highest tier."""
    table = {}
    for text, weight in TIERS:
        for word in text.split():
            table[word] = max(weight, table.get(word, 0))
    return table
